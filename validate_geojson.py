import json
from collections import Counter

def validate_submission():
    with open('/root/makeathon/makeathon-challenge-2026/submission/submission_phase2v4.geojson', 'r') as f:
        data = json.load(f)
        
    features = data.get('features', [])
    print(f"Total Polygons: {len(features)}")
    
    dates = []
    missing_dates = 0
    invalid_geoms = 0
    
    for f in features:
        # Check geometry
        geom = f.get('geometry')
        if not geom or geom.get('type') != 'Polygon' or len(geom.get('coordinates', [])) == 0:
            invalid_geoms += 1
            
        # Check time_step
        ts = f.get('properties', {}).get('time_step')
        if ts is None:
            missing_dates += 1
        else:
            dates.append(ts)
            
    print(f"Invalid Geometries Found: {invalid_geoms}")
    print(f"Missing Time Steps: {missing_dates}")
    print(f"Time Step Distribution (YYMM):")
    for d, c in Counter(dates).most_common():
        print(f"  {d}: {c} polygons")
        
    validation_pass = missing_dates == 0 and invalid_geoms == 0 and len(features) > 0
    print(f"\nFinal Health Check: {'PASSED' if validation_pass else 'FAILED'}")

if __name__ == '__main__':
    validate_submission()
