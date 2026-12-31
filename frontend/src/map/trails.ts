// traits des sentiers du fond OSM, partages avec la legende. Indice = cotation SAC, 0 = sans cotation
export interface Stroke { color: string; dash: number[] | null; width: number }

export const TRAILS: Stroke[] = [
  { color: '#6b7280', dash: [2, 1.6], width: 1.1 },
  { color: '#a8894a', dash: null, width: 1.3 },
  { color: '#7c4a12', dash: null, width: 1.3 },
  { color: '#c026d3', dash: null, width: 1.4 },
  { color: '#9333ea', dash: [4, 1.3], width: 1.4 },
  { color: '#6b21a8', dash: [2, 1.3], width: 1.4 },
  { color: '#3b0764', dash: [0.8, 1.2], width: 1.4 },
]
export const FERRATA: Stroke = { color: '#111827', dash: [0.6, 0.6], width: 2 }
export const TRAILS_ZOOM = 12
