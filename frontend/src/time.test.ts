import { expect, it } from 'vitest'
import { nearDays } from './time'

const day = new Date(2026, 11, 24)
it('le jour se choisit dans les 15 qui viennent, mois suivant compris', () => {
  expect(nearDays(12, day)).toEqual({ min: '2026-12-24', max: '2026-12-31' })
  expect(nearDays(1, day)).toEqual({ min: '2027-01-01', max: '2027-01-08' })
  expect(nearDays(7, day)).toBeNull()
})
