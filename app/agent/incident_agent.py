"""LangGraph AI Agent for incident classification, severity assessment, RAG, and HITL."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.core.config import Settings
from app.models.schemas import (
    AIAnalysisResult,
    ApprovalDecision,
    IncidentCategory,
    RetrievedProcedure,
    SeverityLevel,
    TicketRecord,
)
from app.rag.pipeline import SafetyRAGPipeline


class AgentState(TypedDict, total=False):
    incident_id: str
    title: str
    description: str
    location: str
    affected_system: Optional[str]
    retrieved_procedures: list[dict[str, Any]]
    analysis: dict[str, Any]
    requires_human_approval: bool
    approval_decision: Optional[str]
    approval_reviewer: Optional[str]
    approval_comment: Optional[str]
    ticket: Optional[dict[str, Any]]
    final_status: str


_TEAM_BY_CATEGORY: dict[IncidentCategory, str] = {
    IncidentCategory.SECURITY: "Security Operations Center (SOC)",
    IncidentCategory.DATA_BREACH: "SOC & Data Protection Officer",
    IncidentCategory.INFRASTRUCTURE: "Site Reliability Engineering (SRE)",
    IncidentCategory.SAFETY_HAZARD: "Facilities & EHS Team",
    IncidentCategory.CHEMICAL_SPILL: "EHS & Hazmat Response Team",
    IncidentCategory.COMPLIANCE: "Governance, Risk & Compliance (GRC)",
    IncidentCategory.OPERATIONAL: "IT Operations Team",
}


class IncidentAgent:
    """LangGraph-powered agent with Gemini LLM and human-in-the-loop approval."""

    def __init__(self, settings: Settings, rag_pipeline: SafetyRAGPipeline) -> None:
        self.settings = settings
        self.rag = rag_pipeline
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("retrieve_context", self._retrieve_context)
        builder.add_node("classify_and_assess", self._classify_and_assess)
        builder.add_node("human_approval_gate", self._human_approval_gate)
        builder.add_node("create_ticket", self._create_ticket)
        builder.add_node("handle_rejection", self._handle_rejection)

        builder.add_edge(START, "retrieve_context")
        builder.add_edge("retrieve_context", "classify_and_assess")
        builder.add_conditional_edges(
            "classify_and_assess",
            self._route_after_assessment,
            {
                "needs_approval": "human_approval_gate",
                "auto_ticket": "create_ticket",
            },
        )
        builder.add_conditional_edges(
            "human_approval_gate",
            self._route_after_approval,
            {
                "approved": "create_ticket",
                "rejected": "handle_rejection",
            },
        )
        builder.add_edge("create_ticket", END)
        builder.add_edge("handle_rejection", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _retrieve_context(self, state: AgentState) -> dict[str, Any]:
        query = f"{state['title']}\n{state['description']}"
        procedures = self.rag.retrieve(query)
        return {
            "retrieved_procedures": [p.model_dump(mode="python") for p in procedures]
        }

    def _classify_and_assess(self, state: AgentState) -> dict[str, Any]:
        procedures = [
            RetrievedProcedure.model_validate(p)
            for p in state.get("retrieved_procedures", [])
        ]

        analysis: Optional[AIAnalysisResult] = None
        if self.settings.google_api_key.strip():
            analysis = self._analyze_with_gemini(state, procedures)

        if analysis is None:
            analysis = self._analyze_with_rules(state, procedures)

        return {
            "analysis": analysis.model_dump(mode="python"),
            "requires_human_approval": analysis.requires_human_approval,
        }

    def _analyze_with_gemini(
        self, state: AgentState, procedures: list[RetrievedProcedure]
    ) -> Optional[AIAnalysisResult]:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=self.settings.gemini_model,
                google_api_key=self.settings.google_api_key,
                temperature=0.1,
            )
            sop_context = "\n\n".join(
                f"[{p.source}] {p.title}:\n{p.content}" for p in procedures
            )
            prompt = (
                "You are SentinelAI, an expert incident triage agent. Analyze the incident "
                "using the retrieved safety SOPs and return ONLY valid JSON with keys:\n"
                '{"category": "<security|data_breach|infrastructure|safety_hazard|chemical_spill|compliance|operational>", '
                '"severity": "<low|medium|high|critical>", '
                '"confidence": <float 0..1>, '
                '"summary": "<1-2 sentence summary>", '
                '"reasoning": "<why this category and severity>", '
                '"recommended_actions": ["<step 1>", "<step 2>", "<step 3>"], '
                '"requires_human_approval": <true if severity is high or critical, else false>, '
                '"critical_action_proposed": "<string or null>", '
                '"assigned_team": "<responsible team>"}\n\n'
                f"Incident Title: {state['title']}\n"
                f"Description: {state['description']}\n"
                f"Location: {state.get('location', 'Unspecified')}\n"
                f"Affected System: {state.get('affected_system') or 'N/A'}\n\n"
                f"Retrieved SOPs:\n{sop_context}"
            )
            response = llm.invoke(prompt)
            raw = str(response.content).strip()
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                return None
            payload = json.loads(match.group(0))
            payload["retrieved_procedures"] = [
                p.model_dump(mode="python") for p in procedures
            ]
            return AIAnalysisResult.model_validate(payload)
        except Exception:
            return None

    def _analyze_with_rules(
        self, state: AgentState, procedures: list[RetrievedProcedure]
    ) -> AIAnalysisResult:
        """Deterministic fallback classifier when Gemini API key is absent."""
        text = f"{state['title']} {state['description']}".lower()

        # Category detection
        if any(k in text for k in ("chemical", "acid", "toxic", "hazmat", "fume", "spill")):
            category = IncidentCategory.CHEMICAL_SPILL
            critical_action = "Isolate facility HVAC, dispatch hazmat team, and notify EHS/EPA"
        elif any(k in text for k in ("fire", "smoke", "electrical", "arc", "injury", "evacuate")):
            category = IncidentCategory.SAFETY_HAZARD
            critical_action = "Trigger building evacuation, cut zone power, and dispatch EMS/Fire"
        elif any(k in text for k in ("pii", "gdpr", "hipaa", "privacy", "regulatory", "ssn")):
            category = IncidentCategory.COMPLIANCE
            critical_action = "Lock external data access and initiate 72-hour regulatory breach notice"
        elif any(k in text for k in ("ransomware", "breach", "exfiltrat", "unauthorized", "malware", "phishing", "credential")):
            category = (
                IncidentCategory.DATA_BREACH
                if "exfiltrat" in text or "breach" in text or "leak" in text
                else IncidentCategory.SECURITY
            )
            critical_action = "Quarantine production hosts and revoke all active admin/API credentials"
        elif any(k in text for k in ("outage", "down", "500", "database", "ddos", "latency", "failover", "server")):
            category = IncidentCategory.INFRASTRUCTURE
            critical_action = "Execute multi-region DNS failover and restore primary database snapshot"
        else:
            category = IncidentCategory.OPERATIONAL
            critical_action = "Escalate to on-call operations lead for service intervention"

        # Severity assessment
        if any(k in text for k in ("critical", "ransomware", "active fire", "toxic", "complete outage", "exfiltration", "emergency", "severe", "production down")):
            severity = SeverityLevel.CRITICAL
            confidence = 0.92
        elif any(k in text for k in ("high", "breach", "malware", "spill", "smoke", "degradation", "failover", "unauthorized")):
            severity = SeverityLevel.HIGH
            confidence = 0.85
        elif any(k in text for k in ("warning", "minor", "blocked", "latency", "phishing", "mislabeled")):
            severity = SeverityLevel.MEDIUM
            confidence = 0.78
        else:
            severity = SeverityLevel.LOW
            confidence = 0.74

        requires_approval = severity in {SeverityLevel.CRITICAL, SeverityLevel.HIGH}
        recommended_actions = self._extract_actions(procedures, category)

        return AIAnalysisResult(
            category=category,
            severity=severity,
            confidence=confidence,
            summary=(
                f"Classified as {category.value.replace('_', ' ')} incident with "
                f"{severity.value.upper()} severity based on incident telemetry and SOP matching."
            ),
            reasoning=(
                f"Matched {len(procedures)} safety SOP excerpt(s); severity '{severity.value}' "
                f"triggered {'human approval gate' if requires_approval else 'automated ticket creation'}."
            ),
            recommended_actions=recommended_actions,
            requires_human_approval=requires_approval,
            critical_action_proposed=critical_action if requires_approval else None,
            assigned_team=_TEAM_BY_CATEGORY[category],
            retrieved_procedures=procedures,
        )

    @staticmethod
    def _extract_actions(
        procedures: list[RetrievedProcedure], category: IncidentCategory
    ) -> list[str]:
        actions: list[str] = []
        for proc in procedures[:2]:
            for line in proc.content.splitlines():
                stripped = line.strip()
                if re.match(r"^\d+\.\s+", stripped):
                    clean = re.sub(r"^\d+\.\s+", "", stripped).replace("**", "")
                    actions.append(clean)
                    if len(actions) >= 4:
                        return actions
        if not actions:
            actions = [
                f"Notify {_TEAM_BY_CATEGORY[category]}",
                "Document timeline and preserve system/facility logs",
                "Monitor status until full remediation is verified",
            ]
        return actions

    def _route_after_assessment(self, state: AgentState) -> str:
        if state.get("requires_human_approval"):
            return "needs_approval"
        return "auto_ticket"

    def _human_approval_gate(self, state: AgentState) -> dict[str, Any]:
        analysis = state["analysis"]
        decision_payload = interrupt(
            {
                "incident_id": state["incident_id"],
                "severity": analysis["severity"],
                "critical_action_proposed": analysis.get("critical_action_proposed"),
                "message": "Human approval required before executing critical action and escalating ticket.",
            }
        )
        return {
            "approval_decision": decision_payload.get("decision"),
            "approval_reviewer": decision_payload.get("reviewer"),
            "approval_comment": decision_payload.get("comment"),
        }

    def _route_after_approval(self, state: AgentState) -> str:
        decision = state.get("approval_decision")
        if decision == ApprovalDecision.APPROVED.value:
            return "approved"
        return "rejected"

    def _create_ticket(self, state: AgentState) -> dict[str, Any]:
        analysis = AIAnalysisResult.model_validate(state["analysis"])
        priority_map = {
            SeverityLevel.CRITICAL: "P1 - Critical",
            SeverityLevel.HIGH: "P2 - High",
            SeverityLevel.MEDIUM: "P3 - Medium",
            SeverityLevel.LOW: "P4 - Low",
        }
        ticket = TicketRecord(
            ticket_id=f"TKT-{uuid.uuid4().hex[:8].upper()}",
            incident_id=state["incident_id"],
            title=f"[{analysis.severity.value.upper()}] {state['title']}",
            priority=priority_map[analysis.severity],
            assigned_team=analysis.assigned_team,
            status="open",
            recommended_actions=analysis.recommended_actions,
        )
        return {
            "ticket": ticket.model_dump(mode="python"),
            "final_status": "ticket_created",
        }

    def _handle_rejection(self, state: AgentState) -> dict[str, Any]:
        return {
            "ticket": None,
            "final_status": "rejected",
        }

    def run_initial_analysis(self, initial_state: AgentState) -> dict[str, Any]:
        """Run the LangGraph workflow up to completion or the human approval interrupt."""
        config = {"configurable": {"thread_id": initial_state["incident_id"]}}
        result = self.graph.invoke(initial_state, config=config)
        return result

    def resume_after_approval(
        self,
        incident_id: str,
        decision: ApprovalDecision,
        reviewer: str,
        comment: Optional[str] = None,
    ) -> dict[str, Any]:
        """Resume a paused LangGraph workflow after a human reviewer decides."""
        config = {"configurable": {"thread_id": incident_id}}
        result = self.graph.invoke(
            Command(
                resume={
                    "decision": decision.value,
                    "reviewer": reviewer,
                    "comment": comment,
                }
            ),
            config=config,
        )
        return result
