"""Record this review by stable GBIF occurrence IDs. Never add to baseline."""
from v2_screen import EX, read, image_path, t, require

REVIEWED={6185323718,6159691225,6518342498,6520412530,6171430338}


def main():
    rows=read(EX/"screened.json")
    verified=[]
    for r in rows:
        p=image_path(r)
        require(t.sha(p)==r["sha256"],"Hash mismatch")
        r.update(file=str(p.relative_to(EX)),training=False,individual_verified=False,
                 status="provisional" if r["candidate"] else "unmapped")
        if r["source"]=="Orchard":
            r["reserved_for_holdout_review"]=True
        if r.get("occurrence") in REVIEWED:
            require(r["source"]=="GBIF" and r["candidate"]=="bug" and r["eligible_for_review"]
                    and r["media"]["creator"]==r["author"] and r["license"] in (
                        "https://creativecommons.org/licenses/by/4.0",
                        "https://creativecommons.org/publicdomain/zero/1.0"),"Review metadata")
            r.update(status="verified_external_pilot",domain="natural background, not platform",
                     review="single visible true bug, accepted at broad class level, no track")
            verified.append(r)
    for field in ("observation","group","author","sha256"):
        require(len(set(r[field] for r in verified))==len(verified)==len(REVIEWED),"Linked group")
    t.save_json(EX/"verified.json",verified)
    t.save_json(EX/"provenance.json",rows)
    reserve=[r for r in rows if r["source"]=="Orchard"]
    t.save_json(EX/"holdout_candidates.json",dict(ready=False,source="Orchard",
        groups=sorted({r["group"] for r in reserve}),members=[r["sha256"] for r in reserve],
        reason="No all-class platform coverage or guaranteed independent tracks. Exclude from training."))
    t.save_json(EX/"identity.json",{str(p.relative_to(EX)):t.sha(p) for p in sorted(EX.rglob("*"))
                if p.is_file() and p.suffix.lower() not in (".jpg",".png")})


if __name__=="__main__":
    main()
