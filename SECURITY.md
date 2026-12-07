# Security reporting

Report vulnerabilities privately to aber.islam.dev@gmail.com or use the repository's private vulnerability reporting if it is enabled. Include the affected version, operating system, architecture, a minimal reproduction and the expected impact. Do not post credentials, private corpus text or exploit details in a public issue before coordination.

This project is in beta. Security fixes target the development branch and latest published release. The project does not support older release series. Use maintained Python and Go versions for deployment and source builds.

The native library runs inside the Python process. Report native crashes, memory-safety problems, unsafe archive or build behavior, and unexpected network activity. The package loads models as data. It does not fetch models automatically or execute model-supplied Python code.

Keep build and publishing jobs separate. Use the minimum workflow permissions and retain third-party notices. Only the protected publishing job can request an OpenID Connect token. Ordinary pushes and pull requests do not publish packages.
