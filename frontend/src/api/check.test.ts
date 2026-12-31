import { describe, expect, it } from 'vitest'
import { problem } from './check'
import { failure } from './errors'
import saved from '../../e2e/fixtures/route.json'

const zone = { id: 1, created_at: '', name: 'a', zone_type: 'serac', cost_multiplier: 2, geojson: {}, active: 1 }

describe('forme des reponses', () => {
  it('admet un champ en plus, dit ou est l\'ecart', () => {
    expect(problem('ZoneList', { zones: [{ ...zone, neuf: 1 }], count: 1 })).toBeNull()
    expect(problem('ZoneList', { zones: [zone, { ...zone, id: '2' }], count: 2 })).toBe('ZoneList.zones[1].id')
    expect(problem('ZoneList', { count: 0 })).toBe('ZoneList.zones')
    expect(problem('ZoneList', '<html>')).toBe('ZoneList')
  })
  it('un itineraire enregistre passe, abime non', () => {
    expect(problem('RouteDetail', saved)).toBeNull()
    expect(problem('RouteDetail', { ...saved, geojson: { ...saved.geojson, geometry: { type: 'LineString', coordinates: [[6]] } } }))
      .toBe('RouteDetail.geojson')
  })
})

describe('erreurs', () => {
  it('le code decide du texte, sauf quand la phrase du serveur porte une valeur', () => {
    expect(failure(429, { code: 'busy', detail: 'x' }).message).toMatch(/^Serveur occupé/)
    expect(failure(422, { code: 'no_route', detail: 'Bloqué au km 3.' }).message).toBe('Bloqué au km 3.')
  })
  it('jamais un objet ni du html', () => {
    expect(failure(422, { detail: [{ msg: 'x' }] }).message).toBe('Saisie refusée par le serveur.')
    expect(failure(502, '<html>').message).toMatch(/^Serveur injoignable/)
    expect(failure(500, null).message).toMatch(/^Erreur du serveur/)
    expect(failure(400, { code: 'inconnu_ici' }).message).toMatch(/^Erreur du serveur/)
  })
})
