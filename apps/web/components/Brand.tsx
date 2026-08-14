/** The wordmark. An isometric solid built out of a square plan — the whole
 *  product in one glyph. */
export default function Brand() {
  return (
    <div className="brand">
      <svg
        className="brand-mark"
        viewBox="0 0 32 32"
        aria-hidden="true"
        focusable="false"
      >
        <defs>
          <linearGradient id="bf-mark" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#5B8CFF" />
            <stop offset="100%" stopColor="#8B5CF6" />
          </linearGradient>
        </defs>
        <path d="M16 2.5 L29 10 L16 17.5 L3 10 Z" fill="url(#bf-mark)" />
        <path d="M3 10 L16 17.5 L16 30 L3 22.5 Z" fill="url(#bf-mark)" opacity="0.42" />
        <path d="M29 10 L29 22.5 L16 30 L16 17.5 Z" fill="url(#bf-mark)" opacity="0.7" />
      </svg>
      <span className="brand-name">BuildFlow Studio</span>
      <span className="brand-sub">floor plan → IFC4</span>
    </div>
  );
}
