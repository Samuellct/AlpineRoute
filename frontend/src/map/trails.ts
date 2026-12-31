// traits des sentiers du fond OSM, partages avec la legende. Indice = cotation SAC, 0 = sans cotation
import { dash, trail, width } from '../design/lines.gen.json'

export interface Stroke { color: string; dash: number[] | null; width: number }

const stroke = (id: keyof typeof trail): Stroke => ({ color: trail[id], width: width[id], dash: (dash as Record<string, number[]>)[id] ?? null })

export const TRAILS: Stroke[] = (['ungraded', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6'] as const).map(stroke)
export const FERRATA = stroke('ferrata')
export const TRAILS_ZOOM = 12
