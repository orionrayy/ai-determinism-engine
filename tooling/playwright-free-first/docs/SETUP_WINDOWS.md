# Windows 11 setup checklist

1. Open Windows Terminal or PowerShell and run node --version and npm --version.
2. Install Node.js 24 LTS. The toolkit accepts Node.js 22.x through 26.x.
3. Extract the folder to a user-writable path, e.g. $env:USERPROFILE\Projects\playwright-free-first.
4. If PowerShell blocks scripts, run Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass in that terminal only.
5. Run .\scripts\setup.ps1.
6. Require PREFLIGHT_PASS, DOCTOR_PASS, all four smoke tests and SETUP_PASS.
7. For later checks run .\scripts\verify.ps1.

No administrator privilege is needed when a supported Node.js installation is already available. The installer uses project-local npm dependencies and Chromium, not global npm packages.

If setup fails, preserve the original terminal output. Check disk space, network/proxy/firewall, Node version and browser download logs. Do not disable TLS verification.
