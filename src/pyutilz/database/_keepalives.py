"""TCP keepalives of every PostgreSQL connection of this package."""

# A connection through a silent-drop tunnel fails in about a minute instead of the OS default (two hours on Windows).
TCP_KEEPALIVES = {"keepalives": 1, "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 5}
