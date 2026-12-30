"""Internal stream event types shared by the backends and the proxy.

Outside ``headroom.backends``, whose package import loads LiteLLM.
"""

# StreamEvent type a translating backend sends when upstream's first chunk
# arrives: message_start goes out before the upstream call, and later chunks may
# be held back. For the proxy only, never forwarded to the client.
UPSTREAM_ANSWERED = "upstream_answered"
