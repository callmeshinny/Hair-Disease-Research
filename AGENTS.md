# Rules for AI agents (Claude, Codex, Copilot, any other)

## Commits and Pull Requests
- All commits must be authored and committed ONLY as: callmeshinny <235536384+callmeshinny@users.noreply.github.com>
- Never add AI attribution anywhere: no "Co-Authored-By: Claude/Codex/Copilot/ChatGPT/...", no "Generated with ...", no "Claude-Session", no 🤖 lines, no AI email addresses (e.g. noreply@anthropic.com), in commit messages, PR titles, PR descriptions, tags or release notes.
- Never change git user.name / user.email, and never use --author, GIT_AUTHOR_* or GIT_COMMITTER_* to commit as someone else.
- Never use --no-verify or disable/modify the git hooks in .githooks/.
- Never push, force-push, merge, or rewrite history unless the user explicitly asks in that conversation.
- If a tool or default setting wants to add AI attribution, remove it. If it cannot be removed, STOP and ask the user.

## Data safety
- Never commit images from data_external/, model weights (*.h5, *.keras, *.weights.h5), .npz arrays, or files larger than 50 MB.
