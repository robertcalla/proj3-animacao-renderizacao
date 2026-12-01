from __future__ import annotations

from dataclasses import dataclass

# tipo, lido no shader
KIND_DEFAULT = 0.0
KIND_FLOOR = 1.0
KIND_MIRROR = 2.0


@dataclass(frozen=True)
class Material:
  color: tuple[float, float, float]
  spec: float = 0.3          # intensidade especular
  shininess: float = 32.0
  env: float = 0.0           # fracao refletida do mapa de ambiente
  emissive: float = 0.0
  kind: float = KIND_DEFAULT
