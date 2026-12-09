/** The wordmark: a house whose floor is a plan grid - drawing in, building out. */
export default function Brand() {
  return (
    <div className="brand">
      <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
        <rect x="1" y="1" width="30" height="30" rx="9" fill="var(--accent)" />
        <path
          d="M8 15.5 16 9l8 6.5V23a1 1 0 0 1-1 1H9a1 1 0 0 1-1-1z"
          fill="none"
          stroke="#fff"
          strokeWidth="2"
          strokeLinejoin="round"
        />
        <path d="M16 15v9M8 19.5h16" stroke="#fff" strokeWidth="1.4" strokeOpacity="0.75" />
      </svg>
      <span className="brand-name">
        Floorplan<span className="brand-two">2</span>BIM
      </span>
    </div>
  );
}
