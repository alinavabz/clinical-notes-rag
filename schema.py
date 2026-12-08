"""Pydantic model that every extraction (rules, LLM or spaCy) must pass."""
import re
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, field_validator

FIELDS = ["diagnosis", "procedure", "medications", "body_part"]
EMPTY_VALUES = {"", "none", "n/a", "na", "null", "not mentioned", "not stated", "unknown", "noncontributory"}
MAX_LEN = 300


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis: Optional[str] = None
    procedure: Optional[str] = None
    medications: List[str] = []
    body_part: Optional[str] = None

    @field_validator("diagnosis", "procedure", "body_part", mode="before")
    @classmethod
    def clean_text(cls, v):
        if v is None:
            return None
        if isinstance(v, list):
            v = "; ".join(str(x) for x in v)
        v = re.sub(r"\s+", " ", str(v)).strip(" .,;:")
        if v.lower() in EMPTY_VALUES:
            return None
        return v[:MAX_LEN]

    @field_validator("body_part")
    @classmethod
    def normalize_body_part(cls, v):
        """'Right Eye' -> 'eye', so the same organ groups together."""
        if v is None:
            return None
        v = re.sub(r"(?i)\b(left|right|bilateral|both)\b", "", v.lower())
        return re.sub(r"\s+", " ", v).strip() or None

    @field_validator("medications", mode="before")
    @classmethod
    def clean_medications(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            # "1. Lisinopril 10 mg. 2. Aspirin." or "Lisinopril, aspirin and Lasix"
            v = re.split(r"\s*(?:\d+\.\s+|[,;]|\band\b)\s*", v)
        out = []
        for item in v:
            if not isinstance(item, (str, int, float)):
                raise ValueError(f"medication must be text, got {type(item).__name__}")
            item = re.sub(r"\s+", " ", str(item)).strip(" .,;:")
            if item and item.lower() not in EMPTY_VALUES and item not in out:
                out.append(item[:100])
        return out
