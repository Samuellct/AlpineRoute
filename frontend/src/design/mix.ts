// couleur entre deux jetons, t de 0 a 1
export function mix(from: string, to: string, t: number): string {
  const rgb = (hex: string) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16))
  const [a, b] = [rgb(from), rgb(to)]
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(', ')})`
}
