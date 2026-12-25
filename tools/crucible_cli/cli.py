"""The command line: setup, doctor, start, stop, serve, pull, list."""
import argparse
import errno
import os
import sys
from pathlib import Path

from . import api_key_cmd, doctor, keyfile, launch, logcause, machine, measured, options, packs, rocm, runtime, service, settings as settings_mod, sidecars, steps, update
from .host import Host
from .commands import output_text
from .settings import UNSET

FORWARDED_COMMANDS = ("serve", "pull", "list", "fetch-mtp")
_FORWARDED_HELP = {
    "serve": "serve a model by alias, HF repo, or path (via build/crucible)",
    "pull": "download a model by alias or ORG/REPO[@REV] into the local cache",
    "list": "list cached and local Crucible checkpoints",
    "fetch-mtp": "fetch or extract Qwen4 mtp_fc_hidden_bf16.safetensors",
}

DESCRIPTION = """Run Crucible on a Strix Halo machine.

  ./crucible setup    choose a model that fits this machine, download it, start the server, test it
  ./crucible models   list supported models, disk sizes and RAM fit for this machine
  ./crucible pull     download a model by alias or ORG/REPO[@REV] into the local cache
  ./crucible list     list cached and local Crucible checkpoints
  ./crucible serve    serve a model by alias, HF repo, or path (sets private ROCm LD_LIBRARY_PATH)
  ./crucible api-key  make the API key file for a server that other machines use (no model, no build)
  ./crucible doctor   check the machine and print the fix for each problem
  ./crucible start    start the server again after a stop or a restart
  ./crucible stop     stop the server that this tool started
  ./crucible status   the server, the conversation cache and its SSD writes today
  ./crucible service  install, disable, remove or check the systemd user service (starts at boot, restarts after a fault)
  ./crucible update   move to the newest release (checks every file first, goes back if the new release does not start)
  ./crucible uninstall  remove the service and the install folder (keeps the models unless you add --remove-models)

The command uses only the Python standard library. It never installs system packages and never restarts the machine.
When a system change is needed, it prints the exact text to apply. The one change that setup can apply is the kernel
command line (two GPU memory parameters): it does so with sudo only after you type yes, with a backup of the file.
"""


def _address(text):
    """argparse type for --bind: an IPv4 or IPv6 literal, as the server wants it."""
    try:
        keyfile.address(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an IPv4 or IPv6 address. Use an address such as "
                                         "127.0.0.1, 0.0.0.0 or ::, not a name.") from None
    return text


def _host_name(text):
    """argparse type for --allowed-host: a host name, an IPv4 address or [IPv6], with an optional port."""
    if not settings_mod.host_name_ok(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a host name. Use a name such as llm.example.org, "
                                         "llm.example.org:8443 or [::1], with no scheme and no path.")
    return text


def _gib_day(text):
    """argparse type for --state-write-gib-day: 0 to 65536, as the server takes it."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    if not 0 <= value <= 65536:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number from 0 to 65536.")
    return value


def _tag(text):
    """argparse type for --tag: a release name such as v1.2.3."""
    if not update.TAG_RE.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a release name. Use a name such as v1.2.3.")
    return text


def _common(p):
    p.add_argument("--model", type=str.lower, choices=(*packs.CATALOG_BY_ALIAS, packs.NONE), default=None, metavar="ALIAS",
                   help="the model: " + ", ".join(packs.CATALOG_BY_ALIAS) + ", or none (settings only, no download). "
                        "./crucible models shows which ones fit this machine")
    p.add_argument("--pack", choices=sorted(packs.PACKS), default=None,
                   help="the Flash-Next model by its bits per weight: "
                        + ", ".join(f"{k} is --model {v}" for k, v in sorted(packs.PACK_ALIASES.items())))
    p.add_argument("--models-dir", type=Path, default=None,
                   help="folder for the model files (default: the Hugging Face cache, HF_HUB_CACHE or ~/.cache/huggingface/hub)")
    p.add_argument("--state-dir", type=Path, default=None,
                   help="save the conversation cache in a private folder "
                        "(default for paged-KV models: ~/.cache/crucible/states if setup detects a local SSD; otherwise memory only)")
    p.add_argument("--no-state-dir", action="store_true", help="keep the conversation cache in memory only")
    p.add_argument("--state-disk-gib", type=int, default=None, help="largest size of the cache on the disk (default 200)")
    p.add_argument("--state-write-gib-day", type=_gib_day, default=None, metavar="N",
                   help="SSD wear guard: GiB that the conversation cache may write in one local day (default 300, "
                        "118 TB a year; 0: read only). Compare it with the TBW rating of your SSD")
    p.add_argument("--no-disk-check", action="store_true",
                   help="do not measure the disk of the state folder (a 2 GiB direct write and read, one time)")
    p.add_argument("--port", type=int, default=None, help="server port (default 8790)")
    p.add_argument("--bind", type=_address, default=None, metavar="ADDRESS",
                   help="address to listen on (default 127.0.0.1). A private address needs no key. "
                        "A public address, 0.0.0.0 or :: makes an API key file")
    keys = p.add_mutually_exclusive_group()
    keys.add_argument("--api-key", dest="api_key", action="store_true", default=None,
                      help="use an API key. Setup makes the key file; a saved choice stays until changed")
    keys.add_argument("--no-api-key", dest="api_key", action="store_false",
                      help="stop using the saved API key (private addresses only). Keep the file on disk")
    p.add_argument("--allowed-host", action="append", type=_host_name, default=None, metavar="NAME",
                   help="a Host name that the server accepts besides localhost, 127.0.0.1, [::1] and the bind address "
                        "(for a reverse proxy; repeat the flag for more). The names replace the saved list")
    p.add_argument("--streams", type=int, choices=range(1, 17), default=None, help="sessions at the same time (default: the server fits them to free memory)")
    p.add_argument("--ctx", type=int, default=None, help="tokens per session (default: the server fits it to free memory)")
    p.add_argument("--layout", choices=tuple(measured.LAYOUTS), default=None,
                   help="named sessions of Flash-Next. On a 128 GB machine: default (4 x 262,144), long (1 x 524,288 and 2 x 262,144), "
                        "two-long (2 x 524,288). On a 96 GB machine: default (2 x 262,144), long (1 x 524,288); "
                        "two-long does not fit. "
                        "Above 262,144 tokens the engine uses YaRN and the conversation cache stays in memory")


def parser(repo=None):
    repo = repo or Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(prog="crucible", description=output_text(repo, DESCRIPTION), formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("setup", help="choose a model, download it, start it, test it")
    _common(st)
    st.add_argument("--yes", "-y", action="store_true", help="no questions: use the flags and the defaults (for scripts and agents)")
    st.add_argument("--dry-run", action="store_true", help="print the plan and the checks, change nothing")
    st.add_argument("--smoke", action="store_true", help="after the test request, stop the server and exit")
    st.add_argument("--service", choices=("yes", "no"), default=None,
                    help="install the systemd user service (the question of setup); with --yes and no --service: no service")
    st.add_argument("--private-runtime", choices=("yes", "no"), default=None,
                    help="when the machine has no HIP runtime (ROCm): download a private copy into .crucible (the question of "
                         "setup); with --yes and no --private-runtime: no download")
    st.add_argument("--ngram16", choices=("yes", "no"), default=None,
                    help="build the 16-bit n-gram table (104.3 GB download, 102.4 GB file; see docs/NGRAM16.md for the "
                         "measured rows). The question of setup; with --yes and no --ngram16: the saved choice, else no")
    st.add_argument("--abliterated", choices=("yes", "no"), default=None,
                    help="also serve the abliterated mode (docs/ABLITERATED.md: a public sidecar, its measured costs and "
                         "the responsibility note). For " + ", ".join(sidecars.ABLITERATED_MODELS) + ". The stock model "
                         "stays the default of every request. The question of "
                         "setup (Enter means no); with --yes and no --abliterated: the saved choice, else no")
    st.add_argument("--nemo-trunk", choices=(sidecars.TRUNK_STOCK, sidecars.TRUNK_FULL), default=None,
                    help=f"the trunk weights of nemochonk. {sidecars.TRUNK_FULL} (default): a {sidecars.TRUNK.size / 1e9:.2f} GB download "
                         "with higher precision, about 8.5%% slower decode of one stream. "
                         f"{sidecars.TRUNK_STOCK}: opt out and use the stock trunk. With --yes and no --nemo-trunk: "
                         f"the saved choice, else {sidecars.TRUNK_FULL}")
    st.add_argument("--download-anyway", action="store_true",
                    help="download the model also when a machine check failed (for example before the restart for the "
                         "kernel parameters). Without it, setup stops before the download, or asks")
    st.add_argument("--jobs", type=int, default=None, help="compile jobs (default 1; more need more memory)")
    st.add_argument("--start-timeout", type=int, default=3600, help="seconds to wait for the server (default 3600)")
    st.add_argument("--allow-rocm10", action="store_true",
                    help="no effect: a ROCm 10 compiler builds with no flag now (accepted for the v0.37.2 commands)")
    dr = sub.add_parser("doctor", help="check the machine")
    _common(dr)
    dr.add_argument("--json", action="store_true", help="print the result as JSON")
    dr.add_argument("--for", dest="for_", choices=("start",), default=None,
                    help="only the checks that block a start; exit 0 ready, 75 try again later, 78 bad setting (used by the service)")
    dr.add_argument("--quiet", action="store_true", help="with --for start: print one line for each failure and nothing else")
    dr.add_argument("--check-file", type=Path, default=None,
                    help="with --for start: where to write the result (default .crucible/last-start-check.json)")
    dr.add_argument("--nvme-read-check", action="store_true",
                    help="run a bounded read-only sequential read speed check on an existing model or state file (zero disk writes)")
    up = sub.add_parser("update", help="move to the newest release")
    up.add_argument("--yes", "-y", action="store_true", help="no question (for scripts and agents)")
    up.add_argument("--check", action="store_true", help="only say whether a newer release exists; change nothing")
    up.add_argument("--tag", type=_tag, default=None, metavar="vX.Y.Z", help="install this release, also when it is on hold or older")
    up.add_argument("--source-build", action="store_true", help="build the engine from source instead of the release file")
    up.add_argument("--unattended", action="store_true",
                    help="for the update timer: next to Kiln's unit, change nothing (only an update by hand restarts Kiln)")
    up.add_argument("--allow-rocm10", action="store_true",
                    help="no effect: a ROCm 10 compiler builds with no flag now (accepted for the v0.37.2 commands)")
    up.add_argument("--rollback", action="store_true", help="not a flag: a failed start rolls back by itself (see --tag)")
    un = sub.add_parser("uninstall", help="remove the service and the install folder")
    un.add_argument("--yes", "-y", action="store_true", help="no question (for scripts and agents)")
    un.add_argument("--remove-models", action="store_true", help="also remove the packs in models/ and the conversation cache")
    sa = sub.add_parser("start", help="start the server")
    sa.add_argument("--start-timeout", type=int, default=3600)
    sub.add_parser("stop", help="stop the server")
    sub.add_parser("status", help="the server, the state folder and its writes today against the daily limit")
    mo = sub.add_parser("models", help="list supported models and RAM fit")
    mo.add_argument("--json", action="store_true", help="print the result as JSON")
    api_key_cmd.add_parser(sub)
    for name in FORWARDED_COMMANDS:
        fw = sub.add_parser(name, add_help=False, help=_FORWARDED_HELP[name])
        fw.add_argument("args", nargs=argparse.REMAINDER)
    sv = sub.add_parser("service", help="the systemd user service")
    ssub = sv.add_subparsers(dest="service_cmd", required=True)
    si = ssub.add_parser("install", help="write the unit, enable it, start it")
    si.add_argument("--no-start", action="store_true", help="write and enable the unit, do not start it")
    si.add_argument("--start-timeout", type=int, default=None, help="seconds that systemd waits for the model load")
    ssub.add_parser("uninstall", help="stop, disable and remove the unit")
    ssub.add_parser("disable", help="stop the service and keep it off at boot and login (the unit file stays)")
    ss = ssub.add_parser("status", help="state, restarts, health and why it is down")
    ss.add_argument("--json", action="store_true", help="print the result as JSON")
    ss.add_argument("--unit", default=service.UNIT, help=f"unit name (default {service.UNIT})")
    ss.add_argument("--check-file", type=Path, default=None, help="the last-start-check.json to read")
    sl = ssub.add_parser("logs", help="the journal of the unit")
    sl.add_argument("-f", "--follow", action="store_true", help="keep printing new lines")
    sl.add_argument("-n", "--lines", type=int, default=200, help="lines to print (default 200)")
    for name in ("start", "stop", "restart"):
        ssub.add_parser(name, help=f"{name} the service")
    return ap


def _settings(args, host, repo, **extra):
    try:
        return _build_settings(args, host, repo, **extra)
    except ValueError as exc:  # a bad combination of flags (for example --layout long with --ctx)
        host.out(str(exc))
        raise SystemExit(2) from None


def _yes_no(value):
    return None if value is None else value == "yes"


def _build_settings(args, host, repo, **extra):
    return settings_mod.build(
        repo, host, model=getattr(args, "model", None), pack=getattr(args, "pack", None), models_dir=getattr(args, "models_dir", None),
        state_dir=getattr(args, "state_dir", None) or UNSET, no_state_dir=getattr(args, "no_state_dir", False),
        state_disk_gib=getattr(args, "state_disk_gib", None), port=getattr(args, "port", None),
        state_write_gib_day=getattr(args, "state_write_gib_day", None),
        bind=getattr(args, "bind", None), api_key=getattr(args, "api_key", None),
        allowed_hosts=getattr(args, "allowed_host", None),
        ngram16=_yes_no(getattr(args, "ngram16", None)), abliterated=_yes_no(getattr(args, "abliterated", None)),
        nemo_trunk=getattr(args, "nemo_trunk", None),
        streams=getattr(args, "streams", None), ctx=getattr(args, "ctx", None), layout=getattr(args, "layout", None),
        jobs=getattr(args, "jobs", None), **extra)


def _picker_text(fit):
    """The numbered list of the models that fit the memory class FIT, formatted for 80-column terminals."""
    picks = [(number, packs.CATALOG_BY_ALIAS[alias]) for number, alias in enumerate(packs.PICKS[fit.name], 1)]
    primary = [(n, m) for n, m in picks if m.default_pick]
    other = [(n, m) for n, m in picks if not m.default_pick]
    lines = [f"Models for this {fit.name} machine:"]
    if primary:
        lines.append("Recommended:")
        for number, m in primary:
            lines.append(f" {number:>2}) {m.alias:<15} {m.disk_gb:>3} GB  {m.display_name} {m.bpw}")
            lines.append(f"     RAM {m.ram_tier}, {m.license}")
    if other:
        lines.append("Other variants:")
        for number, m in other:
            bpw = m.bpw if "GB" in m.bpw else f"{m.bpw} bpw"
            lines.append(f" {number:>2}) {m.alias:<15} {m.disk_gb:>3} GB  {bpw:<8}  {m.ram_tier}, {m.license}")
    lines.append(" none: save settings only (no download)")
    return "\n".join(lines)


def _read_choice(text, picks):
    """The alias of a picker answer (a number of the list, an alias, a pack number or none), or None."""
    word = text.strip()
    if word.isdecimal() and 1 <= int(word) <= len(picks):
        return picks[int(word) - 1]
    return packs.choice(word)


def _ask_model(host, saved):
    """The model question. Only a model that fits the memory class is taken."""
    fit = machine.of_host(host)
    if not fit.supported:
        host.out(machine.refusal(machine.memtotal_kb(host)))
        return packs.NONE
    picks = packs.PICKS[fit.name]
    host.out(_picker_text(fit))
    default = saved if saved in (*picks, packs.NONE) else picks[0]
    while True:
        answer = host.prompt("Model: type a number, an alias or none", default)
        alias = _read_choice(answer, picks)
        if alias in picks or alias == packs.NONE:
            return alias
        if alias is None:
            host.out(f"{answer.strip()!r} is not in the list.")
        else:
            host.out(f"{alias} needs a {packs.CATALOG_BY_ALIAS[alias].min_ram_gb} GB machine. This is a {fit.name} machine.")


def _choose_model(args, host, repo):
    """The model of a setup run: --model, --pack or an option of one model, else the question, else the saved model, else the first pick."""
    if args.model is not None or args.pack is not None:
        return
    saved = settings_mod.saved_model(repo)
    if saved is None and (args.layout or args.ngram16 == "yes" or args.nemo_trunk == sidecars.TRUNK_FULL
                          or (args.abliterated == "yes" and args.yes)):
        return  # the option names the model (settings.build). More models take --abliterated, so a terminal run asks
    if not args.yes:
        args.model = _ask_model(host, saved)
    elif saved is None and args.api_key and not args.smoke and args.service != "yes":
        args.model = packs.NONE
        host.out("No model is saved and no --model was given, so setup saves the settings and the API key only. "
                 "To choose a model, add --model ALIAS.")
    elif saved is None:
        fit = machine.of_host(host)
        args.model = packs.default_model(fit)
        host.out(f"No --model was given, so setup takes {args.model}, the first model of the list for this machine. "
                 f"License: {packs.CATALOG_BY_ALIAS[args.model].license}. Another one: --model ALIAS. None: --model none.")


def _ask_modes(args, host, repo, model):
    """The two optional Flash-Next modes. Asked until the config of a Flash-Next model holds an answer."""
    ask = host.prompt
    saved = settings_mod.load_saved(repo)
    entry = packs.CATALOG_BY_ALIAS.get(settings_mod.saved_model(repo, saved) or "")
    answered = saved if entry is not None and entry.family == packs.FLASHNEXT else {}
    if args.ngram16 is None and "ngram16" not in answered:
        host.out(options.NGRAM16_TEXT)
        args.ngram16 = "yes" if ask(options.NGRAM16_QUESTION, "n").strip().lower() in ("y", "yes") else "no"
    _ask_abliterated(args, host, model, answered)


def _ask_abliterated(args, host, model, answered):
    if args.abliterated is None and "abliterated" not in answered and model in sidecars.ABLITERATED_MODELS:
        host.out(options.ablation_text(model))
        args.abliterated = "yes" if host.prompt(options.ABL_QUESTION, "n").strip().lower() in ("y", "yes") else "no"


def _ask_sidecars(args, host, repo, model):
    """The optional sidecars of a model of another family. Asked until the config of that model holds an answer."""
    saved = settings_mod.load_saved(repo)
    # The releases before --nemo-trunk saved "abliterated": false for these models with no question.
    answered = saved if settings_mod.saved_model(repo, saved) == model and "nemo_trunk" in saved else {}
    _ask_abliterated(args, host, model, answered)
    if model != sidecars.TRUNK_MODEL or args.nemo_trunk is not None or "nemo_trunk" in answered:
        return
    host.out(options.TRUNK_TEXT)
    while args.nemo_trunk not in (sidecars.TRUNK_STOCK, sidecars.TRUNK_FULL):
        args.nemo_trunk = host.prompt(options.TRUNK_QUESTION, sidecars.TRUNK_FULL).strip().lower()


def _ask_folders(args, host, probe):
    """The folder of the model, and for paged-KV families the folder of the conversation cache."""
    ask = host.prompt
    if args.models_dir is None and probe.entry is not None and probe.model_state()[0] != "ok":
        folder = Path(ask(f"Folder for the model files ({probe.spec.download_gb} GB)", str(probe.model_folder))).expanduser()
        args.models_dir = None if folder == probe.model_folder else folder
    if probe.paged_kv and args.state_dir is None and not args.no_state_dir and not probe.state_off_yarn:
        # A YaRN context keeps the states in memory (issue 17): no question; the plan line says why.
        # No folder (a saved --no-state-dir): the default is "none", the word of the question (issue 17 review L2).
        default = "none" if probe.state_dir is None else str(probe.state_dir)
        answer = ask("Folder for the conversation cache on the disk (type none to keep it in memory)", default)
        if answer.strip().lower() == "none":
            args.no_state_dir = True
        else:
            args.state_dir = Path(answer).expanduser()


def _ask_settings(args, host, repo):
    """Interactive questions for what the flags did not set."""
    ask = host.prompt
    probe = _settings(args, host, repo)
    if probe.flashnext:
        _ask_modes(args, host, repo, probe.model)
    else:
        _ask_sidecars(args, host, repo, probe.model)
    _ask_folders(args, host, probe)
    if args.port is None:
        args.port = int(ask("Server port", str(probe.port)))
    if args.bind is None:
        other_default = "no" if keyfile.is_loopback(probe.bind) else "yes"
        other = ask("Will other machines use this server?", other_default).strip().lower()
        while other not in ("yes", "y", "no", "n"):
            other = ask("Will other machines use this server?", other_default).strip().lower()
        if other in ("no", "n"):
            args.bind = probe.bind if keyfile.is_loopback(probe.bind) else "127.0.0.1"
        else:
            # Do not guess a LAN interface or silently leave remote access on loopback.
            default = probe.bind if not keyfile.is_loopback(probe.bind) else ""
            host.out("Enter an IP address on this machine, or 0.0.0.0 for all interfaces (public addresses and 0.0.0.0/:: require an API key).")
            args.bind = ask("Listen address", default).strip()
            while True:
                try:
                    _address(args.bind)
                    break
                except argparse.ArgumentTypeError as error:
                    host.out(str(error))
                    args.bind = ask("Listen address", default).strip()
    if args.api_key is None and keyfile.is_private_bind(args.bind) and not keyfile.is_loopback(args.bind):
        key_default = "yes" if probe.api_key_file is not None else "no"
        answer = ask("Use an API key?", key_default).strip().lower()
        while answer not in ("yes", "y", "no", "n"):
            answer = ask("Use an API key?", key_default).strip().lower()
        args.api_key = answer in ("yes", "y")


def _validate(s, host):
    if s.state_dir is not None:
        home = Path(os.path.abspath(host.home))
        sd = Path(os.path.abspath(s.state_dir))
        problem = settings_mod.state_dir_problem(home, s.repo, sd)
        if problem and settings_mod.state_dir_verdict(home, s.repo, sd).code not in doctor.CONTENT_CODES:
            host.out(f"The state folder is not accepted: {problem} "
                     "Use --state-dir DIR with a private folder on a local SSD, or use --no-state-dir.")
            return False
        if problem:
            host.out(f"The state folder is not accepted: {problem} Crucible removes this folder with "
                     "./crucible uninstall --remove-models, so it must be a new or empty folder. "
                     "Use --state-dir DIR on a local SSD, or use --no-state-dir.")
            return False
    return True


def _none_ok(args, host, s):
    """--model none starts nothing, so it does not go with an option or a service that needs a model."""
    if s.entry is not None:
        return True
    if args.smoke or args.service == "yes":
        host.out(f"{'--smoke' if args.smoke else '--service yes'} needs a model. Use --model ALIAS.")
        return False
    if service.installed(host):
        host.out("The service runs the model of the last setup. Remove the service first: ./crucible service uninstall")
        return False
    return True


def _ready(host, s):
    host.out(f"Crucible is ready. Base URL: {s.base_url}/v1")
    models = launch.advertised_models(host, s)
    if models:
        host.out("Models: " + ", ".join(models))
    host.out(keyfile.client_words(s))
    return 0


def _service(args, host, repo):
    s = settings_mod.build(repo, host)
    cmd = args.service_cmd
    if cmd == "install":
        return service.install(host, s, no_start=args.no_start, start_timeout=args.start_timeout)
    if cmd == "uninstall":
        return service.uninstall(host, s)
    if cmd == "disable":
        return service.disable(host, s)
    if cmd == "status":
        return service.status(host, s, as_json=args.json, unit=args.unit, check_file=args.check_file)
    if cmd == "logs":
        return service.logs(host, follow=args.follow, lines=args.lines)
    if cmd == "stop":
        return service.stop(host, s)
    return service.start(host, s, restart=cmd == "restart")


QUESTION = "Install Crucible as a service? It starts at boot and restarts after a fault. (y/n)"


def service_answer(args, host, print_hint=True):
    """"yes" or "no" for the service question. --service answers it. --yes, or no terminal at all, gives "no" and a hint
    line. Without a systemd user manager the question is not asked. Enter means yes."""
    args.service_hint = False
    if args.service:
        return args.service
    ask = host.prompt if host.is_tty else host.tty_prompt
    if args.yes or ask is None:
        args.service_hint = True
        if print_hint:
            host.out(steps.HINT)
        return "no"
    if not service.manager_ok(host):
        host.out("This machine has no systemd user manager, so the service is not offered. " + service.NO_MANAGER)
        return "no"
    answer = ask(QUESTION, "y")
    return "no" if answer.strip().lower() in ("n", "no") else "yes"


RUNTIME_QUESTION = "Download the private ROCm runtime now? (y/n)"
RUNTIME_HINT = ("No HIP runtime (ROCm) was found. Install the current ROCm (10.2 tested) from your system, or run: "
                "./crucible setup --private-runtime yes (downloads a private copy of the runtime into this folder).")


def runtime_answer(args, host, s, repo):
    """"yes" (download the private runtime), "no", "offer" (a dry run: it would ask) or "" (nothing to offer).
    The offer is for a machine with no supported HIP runtime and a prebuilt or release engine (a source build needs
    the compiler of a system ROCm). --private-runtime answers it. --yes, or no terminal, gives "no" and a hint.
    Enter means yes."""
    rt = rocm.detect(host, s.work)
    if rt.state in ("current", "tested"):
        if args.private_runtime == "yes":
            host.out(f"A supported HIP runtime is installed ({rt.source}, {rt.version or 'unknown version'}), so the private runtime is not needed.")
        return ""
    if not doctor.engine_ready(s):
        if args.private_runtime == "yes":
            host.out("The private runtime is for a prebuilt or release engine. A source build needs the compiler of a system ROCm, or install a release binary with install.sh.")
        return ""
    if args.private_runtime:
        return args.private_runtime
    if args.dry_run:
        return "offer"
    ask = host.prompt if host.is_tty else host.tty_prompt
    hint = (
        f"System ROCm {rt.version} is not tested (requires ROCm 10.2+). Run: ./crucible setup --private-runtime yes "
        "(downloads an isolated ROCm 10.2 runtime into .crucible/rocm-runtime without changing system packages) or upgrade to ROCm 10.2+."
        if rt.state == "other"
        else "System HIP libraries have an unknown ROCm version (requires ROCm 10.2+). Run: ./crucible setup --private-runtime yes "
             "(downloads an isolated ROCm 10.2 runtime into .crucible/rocm-runtime without changing system packages) or install ROCm 10.2+."
        if rt.state == "unknown"
        else RUNTIME_HINT
    )
    if args.yes or ask is None:
        host.out(hint)
        return "no"
    try:
        host.out(runtime.offer_text(runtime.load_pin(), s.work, detected=rt))
    except runtime.RuntimeFailed as exc:
        host.out(f"The private runtime is not available: {exc}")
        return "no"
    answer = ask(RUNTIME_QUESTION, "y")
    if answer.strip().lower() in ("n", "no"):
        host.out(hint)
        return "no"
    return "yes"


def models_cmd(host, as_json=False):
    """./crucible models [--json]: list curated multi-family checkpoints and host RAM fit."""
    import json as _json
    mem_kb = machine.memtotal_kb(host)
    fit = machine.fit(mem_kb)
    rows = []
    for m in packs.CATALOG:
        fits = "unknown" if mem_kb is None else "yes" if packs.fits(m, fit) else "no"
        rows.append({
            "alias": m.alias,
            "family": m.family,
            "display_name": m.display_name,
            "repo": m.repo,
            "revision": m.revision,
            "bpw": m.bpw,
            "min_ram_gb": m.min_ram_gb,
            "ram_tier": m.ram_tier,
            "fits": fits,
            "disk_gb": m.disk_gb,
            "license": m.license,
            "modifiers": list(m.modifiers),
            "default_pick": m.default_pick,
        })
    if as_json:
        mem_gib = round(mem_kb / (1024 * 1024), 1) if mem_kb is not None else None
        host.out(_json.dumps({
            "host_class": fit.name,
            "host": {"class": fit.name, "mem_total_gib": mem_gib},
            "models": rows,
        }, indent=2))
        return 0
    host.out(f"Host memory class: {fit.name}")
    host.out(f"{'ALIAS':<16} {'FAMILY':<12} {'RAM':<22} {'FITS':<8} {'DISK':<8} REPO")
    for r in rows:
        repo_disp = r["repo"] if r["revision"] == "main" else f"{r['repo']}@{r['revision']}"
        host.out(f"{r['alias']:<16} {r['family']:<12} {r['ram_tier']:<22} {r['fits']:<8} ~{r['disk_gb']:<4} GB {repo_disp}")
    return 0


def status(host, repo):
    """./crucible status: one line each for the server, the state folder and the SSD writes of today (the ledger)."""
    if not (Path(repo) / ".crucible/config.json").exists():
        host.out("No configuration yet. Run ./crucible setup first.")
        return 1
    s = settings_mod.build(repo, host)
    code, _ = host.http.get(f"{s.base_url}/health") if host.http else (0, "")
    host.out(f"server: {'answers' if code == 200 else 'not running'} at {s.base_url}")
    if code != 200 and not service.installed(host):
        causes = logcause.last_stop(s.work / "server.log")
        if causes:
            host.out(f"last stop of the server ({s.work / 'server.log'}):")
            for line in causes:
                host.out("  " + line)
    if s.state_dir is None:
        host.out(settings_mod.memory_only_line(s))
        return 0
    host.out(f"conversation cache: {s.state_dir} (at most {s.state_disk_gib} GiB)")
    written = settings_mod.ledger_today(s.state_dir, host.clock())
    limit = s.state_write_gib_day
    host.out(f"state writes today: {written / 1e9:.1f} GB of {limit} GiB ({limit * 1024 ** 3 / 1e9:.1f} GB)")
    host.out(settings_mod.write_limit_line(s))
    return 0


_EXEC_NOEXEC_ERRNOS = frozenset({errno.EACCES, errno.ENOEXEC, errno.EISDIR, errno.ETXTBSY})


def _resolve_crucible_bin(repo):
    """Return build/crucible (or rust/target/release/crucible fallback) when present, else None."""
    root = Path(repo)
    for candidate in (root / "build" / "crucible", root / "rust" / "target" / "release" / "crucible"):
        if candidate.is_file():
            return candidate
    return None


def _private_runtime_lib(host, repo):
    """Return <repo>/.crucible/rocm-runtime/lib when no supported system/env ROCm runtime is present, else None."""
    if rocm.detect(host).state in ("current", "tested"):
        return None
    rt = rocm.private(Path(repo) / ".crucible")
    return rt.lib if rt is not None else None


def _prepend_ld_library_path(env, lib_dir):
    """Return a copy of ENV with LIB_DIR prepended to LD_LIBRARY_PATH unless already present or unsafe."""
    merged = dict(env)
    lib_str = os.path.abspath(os.fspath(lib_dir))
    if not lib_str or ":" in lib_str:
        return merged
    existing = merged.get("LD_LIBRARY_PATH", "")
    if lib_str in (os.path.normpath(entry) for entry in existing.split(":") if entry):
        return merged
    merged["LD_LIBRARY_PATH"] = f"{lib_str}:{existing}" if existing else lib_str
    return merged


def _wants_help(args):
    """True only when the first argument after the subcommand is -h or --help."""
    return bool(args) and args[0] in ("-h", "--help")


def _forward_binary(argv, host, repo):
    """Forward serve, pull, list, or fetch-mtp to build/crucible with private ROCm LD_LIBRARY_PATH when installed."""
    cmd = argv[0]
    read_only = cmd == "list" or _wants_help(argv[1:])
    if host.uid == 0 and not read_only:
        host.out("Run ./crucible without sudo. The server runs as your user.")
        return 2
    binary = _resolve_crucible_bin(repo)
    if binary is None:
        expected = Path(repo) / "build" / "crucible"
        host.out(f"No Crucible binary found at {expected}. Run ./crucible setup or make crucible first.")
        return 1
    env = dict(host.env)
    if host.uid == 0:
        env.setdefault("CRUCIBLE_NO_UPDATE_CHECK", "1")
    rt_lib = _private_runtime_lib(host, repo)
    if rt_lib is not None:
        env = _prepend_ld_library_path(env, rt_lib)
    full_argv = [os.path.abspath(os.fspath(binary)), *argv]
    try:
        return host.runner.exec(full_argv, env=env)
    except OSError as exc:
        host.out(f"Failed to run {binary}: {exc}")
        return 126 if exc.errno in _EXEC_NOEXEC_ERRNOS else 127


def main(argv=None, host=None, repo=None):
    repo = Path(repo) if repo else Path(__file__).resolve().parents[2]
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv[:1] == ["--"] and len(raw_argv) >= 2 and raw_argv[1] in FORWARDED_COMMANDS:
        raw_argv = raw_argv[1:]
    if raw_argv and raw_argv[0] in FORWARDED_COMMANDS:
        host = host or Host.real()
        from dataclasses import replace
        emit = host.out
        host = replace(host, out=lambda text: emit(output_text(repo, text)))
        return _forward_binary(raw_argv, host, repo)
    args = parser(repo).parse_args(raw_argv)
    host = host or Host.real()
    # Keep the caller's Host unchanged. All command hints, including JSON fixes, use this install's launcher.
    from dataclasses import replace
    emit = host.out
    host = replace(host, out=lambda text: emit(output_text(repo, text)))
    if args.cmd in FORWARDED_COMMANDS:
        return _forward_binary([args.cmd, *args.args], host, repo)
    read_only = args.cmd in ("doctor", "models") or (args.cmd == "service" and args.service_cmd in ("status", "logs")) or (
        args.cmd == "update" and args.check)
    if host.uid == 0 and not read_only:
        host.out("Run ./crucible without sudo. The server runs as your user.")
        return 2
    if args.cmd == "api-key":
        return api_key_cmd.run(host, repo, args.path, args.force)
    if args.cmd == "models":
        return models_cmd(host, as_json=args.json)
    if args.cmd == "doctor":
        if args.for_ == "start":
            return doctor.for_start(host, _settings(args, host, repo), quiet=args.quiet, as_json=args.json,
                                    check_file=args.check_file)
        return doctor.main(host, _settings(args, host, repo), as_json=args.json, measure=not args.no_disk_check,
                           nvme_read_check=args.nvme_read_check)
    if args.cmd == "service":
        return _service(args, host, repo)
    if args.cmd in ("update", "uninstall"):
        ask = host.prompt if host.is_tty else host.tty_prompt
        run = update.run_update if args.cmd == "update" else update.run_uninstall
        return run(host, repo, args, ask)
    if args.cmd == "stop":
        return steps.stop(host, settings_mod.build(repo, host))
    if args.cmd == "status":
        return status(host, repo)
    if args.cmd == "start":
        if not (repo / ".crucible/config.json").exists():
            host.out("No configuration yet. Run ./crucible setup first.")
            return 1
        s = settings_mod.build(repo, host)
        if s.entry is None:
            host.out("No model is selected. " + doctor.NO_MODEL_FIX)
            return 1
        if service.installed(host):
            return 1 if service.start(host, s) else _ready(host, s)
        run = steps.Setup(host, s, start_timeout=args.start_timeout)
        results = doctor.run_checks(host, s)
        warnings = [r for r in results if r.status == "warn" and r.id in doctor.MEMORY_WARNINGS]
        if warnings:
            host.out(doctor.format_text(warnings))
        bad = [r for r in results if r.status == "fail" and "start" in r.blocks]
        if bad:
            for r in bad:
                host.out(f"FAIL  {r.id}: {r.detail}\n      fix: {r.fix}")
            return 1
        try:
            run.step_start([])
        except steps.StepFailed as exc:
            host.out(f"FAILED: {exc}")
            return 1
        return _ready(host, s)
    # setup
    ask = host.prompt if host.is_tty else host.tty_prompt  # a pipe on stdin (curl | bash): ask on the terminal device
    if not args.yes and ask is None:
        host.out("Setup asks questions, and no terminal is attached. Run it in a terminal, "
                 "or add --yes to use the flags and the defaults (for example: ./crucible setup --yes --model qwen4).")
        return 2
    if args.smoke and args.service == "yes":
        host.out("--smoke stops the server after the test, so it cannot go with --service yes.")
        return 2
    if ask is not None:
        host.prompt = ask
    if not args.yes:
        host.out("Crucible setup (press Enter for defaults).")
        host.out("Uses sudo only if you confirm a kernel-parameter change; never restarts.")
    _choose_model(args, host, repo)
    if not args.yes:
        _ask_settings(args, host, repo)
    s = _settings(args, host, repo)
    if not _validate(s, host) or not _none_ok(args, host, s):
        return 2
    runtime_choice = runtime_answer(args, host, s, repo)
    ask_fn = host.prompt if host.is_tty else host.tty_prompt
    wants = "no" if args.smoke or s.entry is None else service_answer(args, host, print_hint=False)
    if wants == "yes" and not args.dry_run and not service.manager_ok(host):
        host.out(service.NO_MANAGER)
        return 3
    run = steps.Setup(host, s, smoke=args.smoke, start_timeout=args.start_timeout, service=wants,
                      hint=getattr(args, "service_hint", False) and not args.smoke, runtime=runtime_choice,
                      kernel_ask=None if (args.yes or ask_fn is None) else ask_fn,
                      download_anyway=args.download_anyway, measure_disk=not args.no_disk_check)
    if args.dry_run:
        host.out(run.headline())
        run.plan()
        if s.state_dir is not None:
            host.out(settings_mod.write_limit_line(s))
        elif s.state_off_yarn:
            host.out(settings_mod.memory_only_line(s))
        results = steps.run_checks(host, s)
        host.out(doctor.format_text(results))
        bad = steps.download_stoppers(results)
        if bad and s.entry is not None and not args.download_anyway:
            host.out(f"Setup stops before the download of about {s.spec.download_gb} GB, because these checks failed: "
                     f"{', '.join(r.id for r in bad)}. Fix them first, or add --download-anyway.")
        return 0
    if not args.yes:
        host.out(run.headline())
        ready = s.entry is None or s.model_state()[0] == "ok"
        answer = host.prompt("Apply these settings now? (y/n)" if ready else
                             f"Download {s.spec.download_gb} GB and start the server now? (y/n)", "y")
        if answer.strip().lower() not in ("y", "yes"):
            host.out("Stopped. Nothing was changed.")
            return 0
    return run.run()
