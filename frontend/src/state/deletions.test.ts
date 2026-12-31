import { beforeEach, expect, it, vi } from 'vitest'
import { UNDO_MS, deletions, flushDeletions, isDeleted, onDelete, remove, restore } from './deletions'

const send = vi.fn(async () => {})
beforeEach(() => {
  vi.useFakeTimers()
  deletions.set([])
  send.mockReset()
  onDelete(send)
})

it('attend, puis previent le serveur une fois', async () => {
  remove('route', 1, 'a')
  expect(isDeleted(deletions.get(), 'route', 1)).toBe(true)
  expect(isDeleted(deletions.get(), 'zone', 1)).toBe(false)
  await vi.advanceTimersByTimeAsync(UNDO_MS - 1)
  expect(send).not.toHaveBeenCalled()
  await vi.advanceTimersByTimeAsync(1)
  expect(send).toHaveBeenCalledTimes(1)
  expect(deletions.get()).toEqual([])
})

it('retablir : le serveur n\'en sait rien', async () => {
  remove('zone', 1, 'a')
  restore(deletions.get()[0])
  await vi.advanceTimersByTimeAsync(2 * UNDO_MS)
  expect(send).not.toHaveBeenCalled()
  expect(deletions.get()).toEqual([])
})

it('envoie tout de suite sur demande, sans doublon', async () => {
  remove('zone', 1, 'a')
  remove('route', 2, 'b')
  await flushDeletions()
  await vi.advanceTimersByTimeAsync(2 * UNDO_MS)
  expect(send).toHaveBeenCalledTimes(2)
})

it('echec : la ligne revient, le message s\'efface', async () => {
  send.mockRejectedValue(new Error('coupe'))
  remove('route', 1, 'a')
  await flushDeletions()
  expect(deletions.get()[0].status).toBe('failed')
  expect(isDeleted(deletions.get(), 'route', 1)).toBe(false)
  await vi.advanceTimersByTimeAsync(UNDO_MS)
  expect(deletions.get()).toEqual([])
})
