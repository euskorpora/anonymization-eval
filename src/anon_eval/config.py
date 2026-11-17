# ============================================================
# ETIQUETAS
# ============================================================
#
# Deben coincidir con las del repo de preparación de datos
# (src/pii_synth/config.py). Si allí se añade una etiqueta, añadirla aquí.

LABELS = [
    "PER",
    "PER_PARTIAL",
    "ORG",
    "ORG_PARTIAL",
    "LOC",
    "LOC_PARTIAL",
    "PHONE",
    "PHONE_PARTIAL",
    "ID",
    "ID_PARTIAL",
    "EMAIL",
    "EMAIL_PARTIAL",
    "ADDRESS",
    "ADDRESS_PARTIAL",
    "IBAN",
    "IBAN_PARTIAL",
    "CARD",
    "CARD_PARTIAL",
    "TIME",
    "TIME_PARTIAL",
    "AGE",
    "AGE_PARTIAL",
    "QUANTITY",
    "QUANTITY_PARTIAL",
    "USERNAME",
    "USERNAME_PARTIAL",
    "PASSWORD",
    "PASSWORD_PARTIAL",
    "URL",
    "URL_PARTIAL",
    "SERVICE",
    "SERVICE_PARTIAL",
]

PARTIAL_SUFFIX = "_PARTIAL"


# ============================================================
# TIPOS DE ETIQUETA
# ============================================================

# Datos personales / cuasi-identificadores: lo que cuenta para privacidad.
PII_BASE_LABELS = {
    "PER",
    "ORG",
    "LOC",
    "PHONE",
    "ID",
    "EMAIL",
    "ADDRESS",
    "IBAN",
    "CARD",
    "TIME",
    "AGE",
    "USERNAME",
    "PASSWORD",
    "URL",
}

# Contenido comercial: se anota, pero no es PII estricta.
CONTENT_BASE_LABELS = {
    "QUANTITY",
    "SERVICE",
}


def base_label(label: str) -> str:
    return label[: -len(PARTIAL_SUFFIX)] if label.endswith(PARTIAL_SUFFIX) else label


def is_partial(label: str) -> bool:
    return label.endswith(PARTIAL_SUFFIX)


def label_category(label: str) -> str:
    """'pii', 'content' u 'other' (etiquetas que no existen en LABELS)."""
    base = base_label(label)
    if base in PII_BASE_LABELS:
        return "pii"
    if base in CONTENT_BASE_LABELS:
        return "content"
    return "other"
