"""
Configures the workspace interpreter to trust the cluster's system certificate bundle.
"""

import os
import sys
import sysconfig
from pathlib import Path

SYSTEM_CERTIFICATE_BUNDLE = Path("/etc/pki/tls/certs/ca-bundle.crt")


def system_certificate_bundle() -> Path:
    """
    Selects the institutional or Debian system trust store for portable Python builds.
    """

    for bundle in (SYSTEM_CERTIFICATE_BUNDLE, Path("/etc/ssl/certs/ca-certificates.crt")):

        if bundle.is_file() and os.access(bundle, os.R_OK):

            return bundle
    return SYSTEM_CERTIFICATE_BUNDLE


def configure_certificates(bundle: Path | None = None) -> None:
    """
    Uses a readable system bundle when no explicit SSL_CERT_FILE setting is inherited.
    """

    bundle = system_certificate_bundle() if bundle is None else bundle

    if bundle.is_file() and os.access(bundle, os.R_OK):

        os.environ.setdefault("SSL_CERT_FILE", str(bundle))


def install_startup_hook(site_packages: Path | None = None, bundle: Path | None = None) -> Path:
    """
    Installs environment-local certificate setup for direct interpreter calls and child processes.
    """

    if site_packages is None and sys.prefix == sys.base_prefix:

        raise ValueError(
            "Install certificate startup settings with the workspace virtual environment."
        )

    directory = site_packages if site_packages is not None else Path(sysconfig.get_path("purelib"))
    bundle = system_certificate_bundle() if bundle is None else bundle
    destination = directory / "01_workspace_certificates.pth"
    destination.write_text(
        f"import pathlib, runpy; runpy.run_path({str(Path(__file__).resolve())!r})"
        f'["configure_certificates"](pathlib.Path({str(bundle)!r}))\n',
        encoding="utf-8",
    )
    return destination


def main() -> None:
    """
    Installs the startup hook and prints the selected bundle for the bootstrap shell to inherit.
    """

    if sys.argv[1:] != ["--install-startup"]:

        raise SystemExit("Expected --install-startup.")

    install_startup_hook()
    configure_certificates()
    print(os.environ.get("SSL_CERT_FILE", ""))


if __name__ == "__main__":

    main()
