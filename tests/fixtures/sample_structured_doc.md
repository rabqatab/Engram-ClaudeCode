# Auth System Documentation

## Token Refresh Logic {#token-refresh-logic}

The token refresh mechanism handles expired access tokens by requesting
new ones using the refresh token.

Code:
src/auth/service.py::refresh_access_token()

Related:
- auth-bugs.md#refresh-failure
- src/auth/models.py::TokenPair

## Refresh Token Failure Mode {#refresh-failure}

When the refresh token itself is expired, the system forces re-authentication.

Code:
src/auth/service.py::handle_refresh_failure()

Related:
- auth.md#token-refresh-logic
