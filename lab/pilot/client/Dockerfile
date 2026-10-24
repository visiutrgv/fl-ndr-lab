# Client image: the same rclone binary as the storage server, plus Python for the
# scenario runner and curl for background web requests.
ARG RCLONE_TAG=1.70.3
FROM rclone/rclone:${RCLONE_TAG}

# rclone/rclone is Alpine based. py3-yaml is the only Python dependency of the runner.
RUN apk add --no-cache python3 py3-yaml curl ca-certificates

ENV PYTHONPATH=/opt/flndr/src \
    PYTHONUNBUFFERED=1

# The base image's entrypoint is rclone itself; reset it so `docker compose run client
# python3 -m flndr.scenarios ...` works.
ENTRYPOINT []
CMD ["python3", "-m", "flndr.scenarios", "--help"]
