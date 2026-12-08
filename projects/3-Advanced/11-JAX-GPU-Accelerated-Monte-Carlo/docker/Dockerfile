# AMD ROCm build of JAX. Requires a Linux host (or WSL2) with the amdgpu driver.
FROM rocm/jax:latest
WORKDIR /app
COPY pyproject.toml README.md ./
COPY mc_engine ./mc_engine
COPY tests ./tests
RUN pip install --no-cache-dir -e ".[test]" requests
ENV LEMONADE_BASE_URL=http://host.docker.internal:13305/api/v1
ENTRYPOINT ["python", "-m", "mc_engine"]
CMD ["all"]
