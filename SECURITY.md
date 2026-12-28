# Security policy

## Reporting a vulnerability

Please don't open a public issue. Open the **Security** tab and choose
**Report a vulnerability**, which sends a private report.

## What counts

The server listens on 127.0.0.1 only and refuses requests from web pages on other sites.
Reports I want:

- a way for a web page or another machine to reach the model
- a crash or memory error caused by a crafted model file, picture, video, sound or API request
- any input that runs code, or reads or writes files it should not

## Supported versions

Only the latest commit on `main`.
