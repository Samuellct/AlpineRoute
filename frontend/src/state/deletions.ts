// suppression retablissable : la ligne disparait tout de suite, le serveur n'est prevenu qu'apres le delai
import { createStore } from './store'

export type Kind = 'route' | 'zone'
export interface Deletion {
  kind: Kind
  id: number
  name: string
  status: 'waiting' | 'sending' | 'failed'
}

export const UNDO_MS = 8000
const FAILED_MS = 8000

export const deletions = createStore<Deletion[]>([])

type Send = (d: Deletion) => Promise<void>
let send: Send = async () => {}
export const onDelete = (f: Send) => { send = f }

const timers = new Map<string, ReturnType<typeof setTimeout>>()
const keyOf = (d: Pick<Deletion, 'kind' | 'id'>) => `${d.kind}-${d.id}`
const drop = (key: string) => deletions.set(deletions.get().filter(d => keyOf(d) !== key))
const mark = (key: string, status: Deletion['status']) =>
  deletions.set(deletions.get().map(d => (keyOf(d) === key ? { ...d, status } : d)))

async function commit(key: string) {
  clearTimeout(timers.get(key))
  timers.delete(key)
  const d = deletions.get().find(x => keyOf(x) === key)
  if (d?.status !== 'waiting') return
  mark(key, 'sending')
  try {
    await send(d)
    drop(key)
  } catch {
    // la ligne revient dans sa liste, l'echec reste affiche un moment
    mark(key, 'failed')
    timers.set(key, setTimeout(() => drop(key), FAILED_MS))
  }
}

export function remove(kind: Kind, id: number, name: string) {
  const key = keyOf({ kind, id })
  clearTimeout(timers.get(key))
  deletions.set([...deletions.get().filter(d => keyOf(d) !== key), { kind, id, name, status: 'waiting' }])
  timers.set(key, setTimeout(() => commit(key), UNDO_MS))
}

export function restore(d: Deletion) {
  const key = keyOf(d)
  clearTimeout(timers.get(key))
  timers.delete(key)
  drop(key)
}

// avant un calcul (une zone supprimee compterait encore) ou quand la page se ferme
export const flushDeletions = () => Promise.all(deletions.get().filter(d => d.status === 'waiting').map(d => commit(keyOf(d))))

export const isDeleted = (list: Deletion[], kind: Kind, id: number) =>
  list.some(d => d.kind === kind && d.id === id && d.status !== 'failed')
