# Security and scope

The local monitoring app is read-only, serves only bundled artificial evidence,
binds to 127.0.0.1, and does not accept live telemetry, credentials, arbitrary
network imports or device commands. Do not expose the development server
to a network. No authentication or field deployment is implemented.

Never load untrusted joblib/pickle artifacts. Keep operational data, network
files and authorization material outside the repository. If reporting a bug,
include a synthetic reproducer and redact credentials and network information.
The project is a research release candidate, not a certified safety system.
