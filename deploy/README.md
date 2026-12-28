# deploy: charter

Opt-in service and timer templates for a Crucible checkout.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Interface

- [`user-systemd/`](user-systemd/README.md): templates for `crucible-server.service` and the daily `crucible-update.timer` unit (`./crucible update --yes --unattended`). Both stay disabled until installed. See [docs/UPDATES.md](../docs/UPDATES.md) for update timer setup.

## Invariants

- No file in `deploy/` runs automatically. The user installs each unit explicitly.
- Templates contain no host paths and no secrets. Installation replaces placeholders (`@REPO@` in the server unit, `@CHECKOUT@` in the update unit) with paths from the active checkout.
