"""Request bodies accepted by the SignBridge API."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from signbridge.web.config import MAX_SEQUENCE_FRAMES


class SequenceRequest(BaseModel):
    sequence: list[list[list[float]]] = Field(..., max_length=MAX_SEQUENCE_FRAMES, description="Shape (T, 42, 3)")
    top_k: int | None = Field(default=5, ge=1, le=20)
    mode: str | None = Field(default=None, description="Capture mode for diagnostics")
    window_number: int | None = Field(default=None, ge=1)
    hand_stats: dict[str, Any] = Field(default_factory=dict)
    diagnostic: bool = False
    model_variant: str = "production_exp7"
    user_id: str = "default"
    personalization_enabled: bool = False
    vocabulary: Literal["full", "conversation", "demo"] = "full"


class FlatSequenceRequest(BaseModel):
    sequence: list[list[float]] = Field(..., max_length=MAX_SEQUENCE_FRAMES, description="Shape (T, 126)")
    top_k: int | None = Field(default=5, ge=1, le=20)
    mode: str | None = Field(default=None, description="Capture mode for diagnostics")
    window_number: int | None = Field(default=None, ge=1)
    hand_stats: dict[str, Any] = Field(default_factory=dict)
    diagnostic: bool = False
    model_variant: str = "production_exp7"
    user_id: str = "default"
    personalization_enabled: bool = False
    vocabulary: Literal["full", "conversation", "demo"] = "full"


class FingerspellingRequest(BaseModel):
    sequence: list[Any] = Field(
        ...,
        max_length=MAX_SEQUENCE_FRAMES,
        description="List of frames containing landmarks: (T, 92, 3), (T, 276), (T, 42, 3), or frame dicts",
    )
    min_char_prob: float | None = Field(default=0.25, ge=0.0, le=1.0)
    target_len: int | None = Field(default=64, ge=16, le=384)


class PersonalizationSampleRequest(BaseModel):
    sequence: list[list[list[float]]] = Field(..., max_length=64, description="Shape (32, 42, 3)")
    gloss: str = Field(..., min_length=1, max_length=100)
    user_id: str = Field(default="default", min_length=1, max_length=64)
    model_variant: str = "production_exp13"


class PersonalizationUserRequest(BaseModel):
    user_id: str = Field(default="default", min_length=1, max_length=64)


class ContinuousStreamRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)
    frames: list[list[list[float]]] = Field(
        ..., max_length=MAX_SEQUENCE_FRAMES, description="Batch of incremental (42, 3) landmark frames"
    )
    timestamps_ms: list[float] | None = Field(default=None, max_length=MAX_SEQUENCE_FRAMES)
    model_variant: str = "production_exp13"
    user_id: str = "default"
    personalization_enabled: bool = False
    auto_finalize_on_pause: bool = True
    auto_translate_on_pause: bool = True
    top_k: int = Field(default=5, ge=1, le=20)
    vocabulary: Literal["full", "conversation", "demo"] = "full"


class ContinuousFinalizeRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)
    model_variant: str = "production_exp13"
    user_id: str = "default"
    personalization_enabled: bool = True
    translate: bool = True
    clear_after: bool = True
    vocabulary: Literal["full", "conversation", "demo"] = "full"


class ContinuousResetRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)


# DEBUG ENDPOINT — proves exactly what the browser is sending
# Returns full diagnostic data about ONE received payload.
# Does NOT modify model or normalization. Remove in production.
# DIAGNOSTIC ENDPOINTS FOR WEBCAM BOTTLENECKS
class DiagnosticSequenceRequest(BaseModel):
    sequence: list[list[list[float]]] = Field(..., max_length=MAX_SEQUENCE_FRAMES, description="Shape (T, 42, 3)")
    mode: str = Field(..., description="'sign_now' or 'continuous_live'")
    window_number: int = Field(..., description="Inference window counter")
    hand_stats: dict[str, Any] = Field(default_factory=dict)
    model_variant: str = "production_exp7"


class NLPSmoothRequest(BaseModel):
    glosses: list[str] = Field(..., max_length=64, description="List of recognized ASL gloss tokens")
    hypotheses: list[list[dict[str, Any]]] | None = Field(
        default=None,
        description="Optional per-slot Top-K candidate distributions from continuous CSLR",
    )
    non_manual: dict[str, Any] | None = Field(
        default=None,
        description="Optional non-manual markers (wh_question, yn_question, negative)",
    )


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="English sentence to convert to speech")
    voice: str | None = Field("af_sarah", pattern=r"^[a-z]{2}_[a-z]{2,20}$", description="Kokoro voice name")
