"""SQL Server connection built from environment variables (see .env.example)."""
import os

DRIVERS = ("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server", "SQL Server")


def _quote(value: str) -> str:
    """Wrap an ODBC value in braces so characters such as ; cannot add attributes."""
    return "{" + value.replace("}", "}}") + "}"


def build_connection_string(driver: str, env=os.environ) -> str:
    server = env.get("SQLSERVER_HOST")
    if not server:
        raise RuntimeError("SQLSERVER_HOST is not set. Copy .env.example to .env and fill it in.")
    parts = [
        f"DRIVER={{{driver}}}",
        f"SERVER={_quote(server)}",
        f"DATABASE={_quote(env.get('SQLSERVER_DATABASE') or 'AdventureWorksDW2022')}",
    ]
    user = env.get("SQLSERVER_USER")
    if user:
        parts += [f"UID={_quote(user)}", f"PWD={_quote(env.get('SQLSERVER_PASSWORD', ''))}"]
    else:
        parts.append("Trusted_Connection=yes")
    if env.get("SQLSERVER_TRUST_CERTIFICATE", "no").lower() == "yes":
        parts.append("TrustServerCertificate=yes")
    return ";".join(parts) + ";"


def connect():
    """Open a connection, or exit with a message that says what is missing."""
    try:
        import pyodbc
    except ImportError:
        raise SystemExit("pyodbc is missing: pip install -r requirements-extract.txt")
    driver = next((name for name in DRIVERS if name in pyodbc.drivers()), None)
    if driver is None:
        raise SystemExit("No SQL Server ODBC driver found.")
    try:
        return pyodbc.connect(build_connection_string(driver), timeout=10)
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
