FROM 10.10.50.125:5000/is-person-detector:2.3.0-latest-frame@sha256:15eaa25d141b8cc3f50c107da2a3a8fa9d46135b56368ddb2648156ab95a6e6f

USER root
COPY requirements-transport.txt /tmp/requirements-transport.txt
# Remove the generated package shipped in the base so Python imports the wheel.
RUN python -m pip install --break-system-packages --no-cache-dir \
        --only-binary=:all: -r /tmp/requirements-transport.txt && \
    rm -r /app/is_msgs && \
    rm /tmp/requirements-transport.txt

COPY --chown=10001:10001 src/ /app/
USER 10001:10001
