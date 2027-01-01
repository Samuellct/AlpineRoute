// pictos de bibliotheques libres, sources dans design/icons.json
export interface IconData { box: string; paths: string[]; stroke?: number }

export default function Icon({ icon, size = 18, color, className }: { icon: IconData; size?: number; color?: string; className?: string }) {
  return (
    <svg width={size} height={size} viewBox={icon.box} className={className} style={{ flex: 'none', color }} aria-hidden="true"
      fill={icon.stroke ? 'none' : 'currentColor'} stroke={icon.stroke ? 'currentColor' : 'none'}
      strokeWidth={icon.stroke} strokeLinecap="round" strokeLinejoin="round">
      {icon.paths.map(d => <path key={d} d={d} />)}
    </svg>
  )
}
