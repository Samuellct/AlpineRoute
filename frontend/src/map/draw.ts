// outil de dessin d'une zone, charge au premier dessin seulement
import type { Map } from 'maplibre-gl'
import { TerraDraw, TerraDrawPolygonMode } from 'terra-draw'
import { TerraDrawMapLibreGLAdapter } from 'terra-draw-maplibre-gl-adapter'

export function startDrawing(map: Map, onFinish: (zone: object) => void): () => void {
  const draw = new TerraDraw({ adapter: new TerraDrawMapLibreGLAdapter({ map }), modes: [new TerraDrawPolygonMode()] })
  draw.start()
  draw.setMode('polygon')
  draw.on('finish', id => {
    const zone = draw.getSnapshot().find(f => f.id === id)
    if (zone) onFinish(zone)
  })
  return () => {
    try { draw.stop() } catch { /* deja stoppe */ }
  }
}
