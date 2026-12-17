`tools/build_space.sh` puts the freshly built wheel here (`sunbol-0.1.0a1-py3-none-any.whl`)
and writes its sha256 to `sunbol.txt`. The Space's Dockerfile refuses to build if they do not match.
