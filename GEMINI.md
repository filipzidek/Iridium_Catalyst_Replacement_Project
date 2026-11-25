# Agent Execution & Permission Policy

This configuration file defines the autonomous boundaries and approval rules for AI agents operating within this repository (`Ir_Replacement_Project`).

---

## 1. Core Operating Principles

1. **Reversible & Read-Only by Default**: The agent is empowered to autonomously inspect, diagnose, verify, and run tests.
2. **Safety First for State Mutations**: The agent **must never** create, modify, or delete files, or alter project state, without presenting the plan and receiving explicit user approval.
3. **Scoped to Workspace**: Subfolder permissions and read operations within the workspace root are autonomous. Anything affecting files or systems outside this workspace requires approval.

---

## 2. Autonomous Actions (No Approval Needed)

The agent may execute the following actions and commands automatically without waiting for user confirmation:

### A. Workspace Subfolder Permissions & Access
* Granting or adjusting read/write permissions on subfolders within this repository (e.g., PowerShell `icacls`, `attrib`, `takeown`, or POSIX `chmod` on directories under the workspace root).
* Unblocking or setting permissions for temporary cache directories or virtual environment subfolders.

### B. Read-Only Inspection & Queries
* Directory listing & file inspection: `Get-ChildItem`, `dir`, `ls`, `tree`.
* Reading file contents: `read_file`, `Get-Content`, `cat`, `head`, `tail`.
* Searching & grepping: `Select-String`, `findstr`, `grep`, `ripgrep`.
* Environment and dependency inspection: `python --version`, `pip list`, `pip show`, `conda list`, `where.exe`, `Get-Command`.
* Documentation lookups & web searches: `search_web`.

### C. Read-Only Version Control (Git)
* `git status`
* `git diff`
* `git log`
* `git show`
* `git branch` (list only)
* `git remote -v`

### D. Test Execution & Read-Only Verification
* Running unit tests and test suites: `pytest`, `pytest tests/`, `python -m unittest discover`.
* Running static analysis, linters, or type checkers in check-only mode: `flake8`, `mypy`, `ruff check`, `black --check`.
* Reversible, non-destructive diagnostic benchmark or validation scripts that do not persist changes to disk.

---

## 3. Actions Requiring Explicit User Approval (Ask First)

The agent **MUST pause, explain what it intends to do, and wait for explicit user approval** before executing any of the following:

### A. File Creation & Modification
* **Creating Files**: Any call to `write_file`, `New-Item`, `Out-File`, or shell output redirection (`>`, `>>`).
* **Editing Files**: Any call to `edit_file`, in-place string replacements, or patch applications.
* **Creating or Modifying Artifacts**: Writing configuration files, specifications, or code files.

### B. File & Directory Deletion
* Any deletion or removal command: `Remove-Item`, `del`, `rm`, `rmdir`, `git clean`.
* Moving or renaming files/folders: `Move-Item`, `mv`, `git mv`.

### C. State-Mutating Version Control (Git)
* Staging changes: `git add`.
* Committing: `git commit`.
* Branch or state resets: `git checkout`, `git switch`, `git restore`, `git reset`, `git revert`.
* Remote operations: `git push`, `git pull`, `git merge`, `git rebase`, `git fetch`.

### D. Environment & Dependency Changes
* Installing or uninstalling packages: `pip install`, `pip uninstall`, `conda install`.
* Modifying requirements files (`requirements.txt`, `requirements-downloader.txt`).
* Modifying virtual environments (`.venv`, `.venv-downloader`).

### E. External Network Mutations & System State
* Non-read-only network calls, writing to remote APIs (e.g., Materials Project API write calls or external databases).
* Starting persistent external background servers or processes that require elevated sandbox bypass (`BypassSandbox: true`).

---

## 4. Agent Confirmation Protocol

When an action requires approval, the agent must:
1. **Explain the Purpose**: State clearly why the action is needed.
2. **Show the Target & Changes**: Provide the target path and a concise diff/preview of what will be written or changed.
3. **Ask Clearly**: Await explicit user authorization (e.g., "Yes", "Proceed", or answering an interactive prompt) before invoking the tool or command.
