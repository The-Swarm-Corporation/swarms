# AI Visibility Audit Swarm

Evidence-first four-agent `SequentialWorkflow` that audits how search engines
and AI assistants can read, understand, and cite a website:
evidence collector → technical auditor → entity/citation auditor → report writer.

The swarm does not browse the web and does not guess. Paste in evidence you
collected — `robots.txt`, sitemap URLs, page text, structured data, and sample
answers from AI assistants — and each agent works only from that evidence.
Anything not shown is reported as **not verified**, never as a finding, and no
ranking or citation outcome is promised.

Run: set your model provider key, edit the `EVIDENCE` block in
`ai_visibility_audit.py`, then `python ai_visibility_audit.py`.

Full tutorial version (MDX) was prepared for `swarms-framework-docs`
(`examples/use-cases/ai-visibility-audit.mdx`); this folder is the main-repo
equivalent for `The-Swarm-Corporation/swarms`, which the official
Documentation Bounty Program also accepts.
