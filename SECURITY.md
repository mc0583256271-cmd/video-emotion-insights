# Security Policy

## Supported versions

This is a portfolio project with a single release line. Security fixes are made on the `main` branch
only; the live demo and the `latest` image on GHCR are rebuilt from `main`.

| Version | Supported |
|---|---|
| `main` (latest) | ✅ |
| older commits / image tags | ❌ |

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report privately through GitHub: open the repository's **Security** tab and click
**Report a vulnerability** (GitHub private vulnerability reporting). Please include:

* what is affected (the app, the Docker image, a workflow) and the commit or image tag,
* steps to reproduce or a proof of concept (for example, a sample file),
* the impact you expect.

## What to expect

* An acknowledgement within **7 days**.
* An assessment and, if the report is confirmed, a fix or mitigation plan within **30 days**,
  depending on severity and complexity.
* Credit in the fix's release notes or advisory, unless you prefer to stay anonymous.

This project is maintained by one person in their own time, so these are goals, not guarantees.

## Scope

In scope: the code in this repository, its GitHub Actions workflows and the published Docker image.
Out of scope: vulnerabilities in third-party services (Streamlit Community Cloud, Hugging Face Hub,
GitHub) and in upstream dependencies – please report those upstream (Dependabot tracks their fixes
here). Denial of service against the free public demo is a known limitation (see the README's
Security section) and is not treated as a vulnerability.

The protections that exist and their limitations are described in the
[Security section of the README](README.md#security).
