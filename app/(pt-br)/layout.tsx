import "katex/dist/katex.min.css";
import "../globals.css";
import { portugueseMetadata } from "../metadata";

export const metadata = portugueseMetadata;

export default function PortugueseRootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="pt-BR"><body>{children}</body></html>;
}
