import numpy as np

class VehicleHealthAggregator:
    def __init__(self):
        # Weights for the overall health score (customizable)
        self.weights = {
            'engine': 0.4,
            'brakes': 0.3,
            'battery': 0.1,
            'tires': 0.2
        }

    def aggregate(self, engine_rul, brakes_prob, battery_loss, tire_status):
        """
        Aggregates individual subsystem metrics into a holistic vehicle health score.
        
        Args:
            engine_rul (float): Predicted RUL in cycles.
            brakes_prob (float): Probability of APS failure (0-1).
            battery_loss (float): Reconstruction error from VAE.
            tire_status (int): 0=OK, 1=Fail.
            
        Returns:
            dict: {
                'health_score': float (0-100, 100=Perfect),
                'status': str (Good, Warning, Critical),
                'critical_systems': list
            }
        """
        # Normalize inputs to 0-1 Risk Scores (1 = High Risk)
        
        # Engine: If RUL < 20, High Risk.
        engine_risk = 1.0 if engine_rul < 20 else max(0, (100 - engine_rul) / 100)
        
        # Brakes: Prob is already 0-1 risk.
        brakes_risk = brakes_prob
        
        # Battery: Anomaly threshold (heuristic: loss > 0.1 is bad)
        battery_risk = min(1.0, battery_loss * 10) 
        
        # Tires: Binary status
        tires_risk = float(tire_status)
        
        # Weighted Risk
        total_risk = (
            engine_risk * self.weights['engine'] +
            brakes_risk * self.weights['brakes'] +
            battery_risk * self.weights['battery'] +
            tires_risk * self.weights['tires']
        )
        
        health_score = max(0, 100 * (1 - total_risk))
        
        # Determine Status
        critical = []
        if engine_risk > 0.8: critical.append("Engine")
        if brakes_risk > 0.5: critical.append("Brakes")
        if battery_risk > 0.8: critical.append("Battery")
        if tires_risk > 0.0: critical.append("Tires")
        
        if len(critical) > 0:
            status = "Critical"
        elif health_score < 70:
            status = "Warning"
        else:
            status = "Good"
            
        return {
            'health_score': round(health_score, 1),
            'status': status,
            'critical_systems': critical,
            'details': {
                'engine_risk': round(engine_risk, 2),
                'brakes_risk': round(brakes_risk, 2),
                'battery_risk': round(battery_risk, 2),
                'tires_risk': round(tires_risk, 2)
            }
        }
