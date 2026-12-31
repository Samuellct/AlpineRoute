// calques facultatifs de la carte, sans rendu
import type { Map } from 'maplibre-gl'
import {
  useAlpineRoutesOverlay, useAltitudeOverlay, useCostOverlay, useGlaciersOverlay, useSegmentsOverlay, useSlopesOverlay,
} from '../hooks/useOverlays'
import type { OverlayId, ShownResult } from '../types'

export default function MapOverlays({ map, overlays, result }: { map: Map | null; overlays: OverlayId[]; result: ShownResult | null }) {
  useSlopesOverlay(map, overlays)
  useGlaciersOverlay(map, overlays)
  useCostOverlay(map, overlays, result)
  useAlpineRoutesOverlay(map, overlays)
  useSegmentsOverlay(map, overlays)
  useAltitudeOverlay(map, overlays, result)
  return null
}
