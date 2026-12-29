"""Plugin contract for a self-hosted or third-party live voice engine.

The engine speaks GPT-Live's WebRTC dialect: the Desktop renderer makes the offer, the provider
exchanges it for the answer on the gateway (keys stay there), and media then flows between the
renderer and the voice server. Hermes stays the brain through client delegation.

Adapted from NousResearch/hermes-agent PR #173810 (MIT) by TheDesignFounder: the registry and
registrar come from there; the transport is the GPT-Live session exchange instead of its relay.
"""

from abc import abstractmethod
from typing import Any, Optional

from agent.provider_base import ProviderBase


class RealtimeVoiceProvider(ProviderBase):
    """An opt-in live engine. Use the plugin ID as name. Keep authentication on the gateway."""

    def is_available(self) -> bool:
        """Check local configuration only. Never open a call or do network I/O."""
        return True

    def live_status(self) -> dict[str, Any]:
        """Optional non-secret picker details: ``voice``, ``voices`` (``[{"id", "name"}]``) and
        ``voice_key`` (the ``plugins.entries.<id>.`` config key a voice choice is written to).
        Polled: cache anything that needs the network and bound it tightly."""
        return {}

    @abstractmethod
    def create_session(self, sdp_offer: str, history: Optional[list] = None) -> dict[str, Any]:
        """Exchange the renderer's SDP offer for ``{"session": {"id"}, "transport":
        {"type": "webrtc", "sdp"}}``. Raise ``ValueError`` for a missing setting and
        ``RuntimeError`` (without credentials in the text) when the server refuses.

        An implementation that also takes ``session_id: str = ""`` is given the stored id of
        the chat the call was started from. It comes from the client: verify it before use."""
