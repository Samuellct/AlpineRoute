// lecture des fichiers de carte par morceaux (requetes Range). Le lecteur n'est charge qu'au premier besoin
import * as maplibregl from 'maplibre-gl'

type Reader = InstanceType<typeof import('pmtiles').Protocol>
let reader: Promise<Reader> | null = null

export function addPmtilesProtocol() {
  maplibregl.addProtocol('pmtiles', async (params, abort) => {
    reader ??= import('pmtiles').then(m => new m.Protocol())
    return (await reader).tile(params, abort)
  })
}

export const pmtilesUrl = (path: string) => `pmtiles://${location.origin}/api${path}`
