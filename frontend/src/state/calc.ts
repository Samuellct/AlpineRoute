// le calcul suivi et le resultat affiche. Un seul a la fois
import type { CalcInput, ShownResult } from '../types'
import type { Settings } from './request'

export interface CalcState {
  id: number                   // calcul suivi ; les messages d'un autre sont ignores
  status: 'idle' | 'running' | 'done' | 'error'
  progress: number
  step: string
  error: string | null
  input: CalcInput | null      // ce qui a ete envoye
  result: ShownResult | null
  settings: Settings | null    // reglages du resultat affiche
}

export const noCalc: CalcState = {
  id: 0, status: 'idle', progress: 0, step: '', error: null, input: null, result: null, settings: null,
}

export type CalcAction =
  | { type: 'start'; input: CalcInput; settings: Settings }
  | { type: 'cancel' }
  | { type: 'progress'; id: number; progress: number; step: string }
  | { type: 'done'; id: number; result: ShownResult }
  | { type: 'failed'; id: number; error: string }
  | { type: 'show'; result: ShownResult; settings: Settings }   // itineraire enregistre
  | { type: 'clear' }

export function calcReducer(s: CalcState, a: CalcAction): CalcState {
  // message d'un calcul abandonne
  if ('id' in a && (a.id !== s.id || s.status !== 'running')) return s
  switch (a.type) {
    case 'start':
      return { ...noCalc, id: s.id + 1, status: 'running', step: 'init', input: a.input, settings: a.settings }
    case 'cancel':
      return s.status === 'running' ? { ...noCalc, id: s.id } : s
    case 'progress':
      return { ...s, progress: a.progress, step: a.step }
    case 'done':
      return { ...s, status: 'done', result: a.result }
    case 'failed':
      return { ...s, status: 'error', error: a.error }
    case 'show':
      return { ...noCalc, id: s.id + 1, status: 'done', result: a.result, settings: a.settings }
    case 'clear':
      return { ...noCalc, id: s.id + 1 }
  }
}
