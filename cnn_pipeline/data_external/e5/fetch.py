import json,urllib.request as u,urllib.parse as p,hashlib,datetime
from pathlib import Path
root=Path(__file__).parent
old=json.loads((root.parent/'v4a_v2/screened.json').read_text())
authors={r['author'].lower() for r in old if r['source']=='GBIF'}
dates={r['date'][:10] for r in old if r['source']=='GBIF'}
def get(k,**args):
    with u.urlopen('https://api.gbif.org/v1/'+k+'?'+p.urlencode(args),timeout=12) as f:return json.load(f)
sites=set()
for name,country in zip(['Eurydema oleracea','Dolycoris baccarum','Carpocoris fuscispinus','Coreus marginatus','Palomena prasina','Eurydema ornata','Dolycoris baccarum','Carpocoris purpureipennis'],['AT','FR','IT','NL','CH','ES','GB','DE']):
 try:
    m=get('species/match',name=name)
    if m.get('canonicalName')!=name or m['status']!='ACCEPTED' or m['family'] not in ('Pentatomidae','Coreidae'):continue
    page=get('occurrence/search',taxon_key=m['usageKey'],country=country,media_type='StillImage',basis_of_record='HUMAN_OBSERVATION',has_coordinate='true',year='2024,2025',month='5,9',limit=200)
    n=0
    for r in page['results']:
        day=r.get('eventDate','')[:10]
        who=r.get('recordedBy','').lower()
        site=(round(r['decimalLatitude'],1),round(r['decimalLongitude'],1))
        if not who or who in authors or site in sites or len(day)!=10 or day in dates or r.get('species')!=name or r.get('speciesKey')!=m['usageKey'] or r.get('countryCode')!=country or r.get('hasGeospatialIssues'):continue
        for a in r['media']:
            url=a.get('identifier','')
            if not url.startswith('https://inaturalist-open-data.s3.amazonaws.com/photos/') or not a.get('creator') or (a.get('license') or '').replace('http:','https:').rstrip('/') not in ['https://creativecommons.org/licenses/by/4.0','https://creativecommons.org/publicdomain/zero/1.0']:continue
            try:
                with u.urlopen(url,timeout=10) as f:b=f.read(4000001)
            except OSError:continue
            if len(b)>4000000 or not b.startswith(b'\xff\xd8'):continue
            dest=root/str(r['key'])
            with dest.with_suffix('.jpg').open('xb') as f:f.write(b)
            with dest.with_suffix('.json').open('x') as f:json.dump(dict(match=m,media=a,sha256=hashlib.sha256(b).hexdigest(),grid=site,retrieved=datetime.date.today().isoformat(),**{k:r.get(k) for k in ('key','occurrenceID','datasetKey','eventDate','recordedBy','countryCode','identifiedBy','identificationVerificationStatus','coordinateUncertaintyInMeters')}),f,indent=2)
            authors.add(who);dates.add(day);sites.add(site);n+=1;break
        if n==3:break
    print(country,name,n,flush=True)
 except Exception as e:print(name,repr(e))
