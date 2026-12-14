"""Server identity (G-W5-3).

The vectors are shared with the JavaScript SDK
(sdk-js/src/__tests__/serverIdentity.test.ts): the same endpoint must give the
same identity in both SDKs, or a baseline pinned from one would refuse calls
from the other.
"""

import pytest

from execlave import Execlave, server_identity_of
from execlave.server_identity import canonical_server_endpoint

VECTORS = [
    (
        "https://MCP.GitHub.com:443/sse/?token=secret#x",
        "f90cf07dfd11c90c9baae6f52c2a574b5d72453e2ef6516bfc03918c02e2fcf6",
    ),
    (
        "http://user:pw@localhost:8080/mcp",
        "58e5caeb461afc50195e1259836f8a44fa8a8775821622f431cae97a9e3e9188",
    ),
    (
        {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"]},
        "fa0a1739dd38012c125d4dd55b72706c0779f204a66e2b88db2ede6b95474540",
    ),
]


@pytest.mark.parametrize("endpoint,expected", VECTORS, ids=["https", "http-port", "stdio"])
def test_matches_the_shared_vector(endpoint, expected):
    assert server_identity_of(endpoint) == expected


def test_leaves_credentials_query_and_fragment_out():
    assert canonical_server_endpoint("https://u:p@mcp.example.com/a/?k=v#f") == [
        "url",
        "https",
        "mcp.example.com",
        None,
        "/a",
    ]


def test_tells_two_hosts_apart():
    assert server_identity_of("https://mcp.github.com/sse") != server_identity_of(
        "https://mcp.github.evil.com/sse"
    )


@pytest.mark.parametrize("endpoint", ["github", "ftp://x/y", {"command": ""}, 42])
def test_refuses_what_is_not_an_endpoint(endpoint):
    with pytest.raises(TypeError):
        server_identity_of(endpoint)


def test_tool_descriptor_adds_the_identity_when_an_endpoint_is_given():
    d = Execlave.tool_descriptor(
        "github", "read_file", {"name": "read_file"}, server_endpoint="https://mcp.github.com/sse"
    )
    assert d["serverIdentity"] == VECTORS[0][1]
    assert "serverIdentity" not in Execlave.tool_descriptor("github", "read_file", {"name": "read_file"})
