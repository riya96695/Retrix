import { Scale } from 'lucide-react';
import { Link } from 'react-router-dom';

export default function BrandMark({ to = '/' }) {
  return (
    <Link to={to} className="brand">
      <span className="brand-icon" aria-hidden="true">
        <Scale size={16} />
      </span>
      <span>Adaptive RAG</span>
    </Link>
  );
}
