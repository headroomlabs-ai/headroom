target "docker-metadata-action" {}

target "_common" {
  context    = "."
  dockerfile = "Dockerfile"
  platforms  = ["linux/amd64", "linux/arm64"]
}

target "runtime-default" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime"
  args = {
    HEADROOM_EXTRAS = "proxy,bedrock,redis"
    RUNTIME_USER    = "nonroot"
  }
}

target "runtime" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime"
  args = {
    HEADROOM_EXTRAS = "proxy,bedrock,redis"
    RUNTIME_USER    = "root"
    RUNTIME_HOME    = "/root"
  }
}

target "runtime-nonroot" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime"
  args = {
    HEADROOM_EXTRAS = "proxy,bedrock,redis"
    RUNTIME_USER    = "nonroot"
  }
}

target "runtime-otel" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime"
  args = {
    HEADROOM_EXTRAS = "proxy,bedrock,redis,otel"
    RUNTIME_USER    = "root"
    RUNTIME_HOME    = "/root"
  }
}

target "runtime-otel-nonroot" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime"
  args = {
    HEADROOM_EXTRAS = "proxy,bedrock,redis,otel"
    RUNTIME_USER    = "nonroot"
  }
}

target "runtime-code" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime"
  args = {
    HEADROOM_EXTRAS = "proxy,code,bedrock,redis"
    RUNTIME_USER    = "root"
    RUNTIME_HOME    = "/root"
  }
}

target "runtime-code-nonroot" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime"
  args = {
    HEADROOM_EXTRAS = "proxy,code,bedrock,redis"
    RUNTIME_USER    = "nonroot"
  }
}

target "runtime-slim" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime-slim"
  args = {
    HEADROOM_EXTRAS = "proxy,bedrock,redis"
    RUNTIME_USER    = "root"
    RUNTIME_HOME    = "/root"
  }
}

target "runtime-slim-nonroot" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime-slim"
  args = {
    HEADROOM_EXTRAS = "proxy,bedrock,redis"
    RUNTIME_USER    = "nonroot"
  }
}

target "runtime-code-slim" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime-slim"
  args = {
    HEADROOM_EXTRAS = "proxy,code,bedrock,redis"
    RUNTIME_USER    = "root"
    RUNTIME_HOME    = "/root"
  }
}

target "runtime-code-slim-nonroot" {
  inherits = ["_common", "docker-metadata-action"]
  target   = "runtime-slim"
  args = {
    HEADROOM_EXTRAS = "proxy,code,bedrock,redis"
    RUNTIME_USER    = "nonroot"
  }
}
