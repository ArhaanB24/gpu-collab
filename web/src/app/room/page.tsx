import { Suspense } from "react";
import { RoomView } from "@/components/RoomView";

export default function RoomPage() {
  return (
    <Suspense fallback={<p className="p-8">Loading…</p>}>
      <RoomView />
    </Suspense>
  );
}
