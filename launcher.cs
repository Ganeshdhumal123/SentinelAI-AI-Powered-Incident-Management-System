using System;
using System.Diagnostics;
using System.IO;
using System.Threading;

class SentinelLauncher
{
    static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        Directory.SetCurrentDirectory(baseDir);

        Console.Title = "SentinelAI - Incident Management System";
        Console.WriteLine("==========================================");
        Console.WriteLine("  SentinelAI - Starting Server...         ");
        Console.WriteLine("==========================================");

        string envPath = Path.Combine(baseDir, ".env");
        string envExamplePath = Path.Combine(baseDir, ".env.example");
        if (!File.Exists(envPath) && File.Exists(envExamplePath))
        {
            File.Copy(envExamplePath, envPath);
            Console.WriteLine("[Setup] Created .env from .env.example");
        }

        string venvPython = Path.Combine(baseDir, ".venv", "Scripts", "python.exe");
        string pythonExe = File.Exists(venvPython) ? venvPython : "python";

        Console.WriteLine("[Server] Using Python: " + pythonExe);
        Console.WriteLine("[Server] Dashboard will open at http://127.0.0.1:8000/");
        Console.WriteLine("[Server] Press Ctrl+C to stop.\n");

        Thread browserThread = new Thread(() =>
        {
            Thread.Sleep(2500);
            try
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = "http://127.0.0.1:8000/",
                    UseShellExecute = true
                });
            }
            catch { }
        });
        browserThread.IsBackground = true;
        browserThread.Start();

        try
        {
            ProcessStartInfo psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments = "-m uvicorn app.main:app --host 127.0.0.1 --port 8000",
                WorkingDirectory = baseDir,
                UseShellExecute = false
            };

            using (Process proc = Process.Start(psi))
            {
                proc.WaitForExit();
                return proc.ExitCode;
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("[Error] Failed to start SentinelAI: " + ex.Message);
            Console.WriteLine("Press any key to exit...");
            Console.ReadKey();
            return 1;
        }
    }
}
