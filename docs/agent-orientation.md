# Experimental local agent orientation

This opt-in Claude Code hook captures verified Python definition locations from Read, Grep and common shell results. It appends a short hint to a new Agent or Task assignment. It does not install itself, automatically grant permissions or alter prior messages. Run in a trusted checkout where parent and children have identical source permissions.

From the repository root, run the following with Python 3.11 or newer.

```sh
script="$PWD/headroom/agent_orientation.py"
claude --settings "$(python3 -I "$script" settings)"
```

Use `settings --evidence` for approximate call information. For the separate source experiment, use `settings --excerpts`. It can forward raw source including sensitive text and comments into the child prompt. It requires a visible import, call and matching implementation in the candidate set and skips detected reviews. This is a heuristic, with no guarantee of savings. Avoid it on untrusted repositories.

Metadata is stored under `~/.headroom/orientation` with six-hour session eligibility and lazy cleanup on writes. The optional `index` command builds a persistent tracked-file symbol map for use with `settings --use-index`. It bypasses Claude file permission rules and requires explicit trust in all tracked files. File hashes are checked before use. Excerpts never use the tracked index. Stop passing the settings to disable. Run `python3 -I "$script" clear` to remove the project databases after stopping hooks. Leave uninstalled for zero-retention deployments. A separate proxy's flags do not configure the hook process.
