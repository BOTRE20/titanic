import gradio as gr
import pandas as pd
import joblib

# Charger le modèle XGBoost pré-entraîné
model = joblib.load("xgb_model.pkl")

# Fonction de prédiction
def predict_transported(HomePlanet, CryoSleep, Destination, Age, VIP,
                        RoomService, FoodCourt, ShoppingMall, Spa, VRDeck,
                        PassengerNo, F2, F3, LeasureBill):
    
    # Nouvelle donnée
    new_data = pd.DataFrame([{
        'HomePlanet': int(HomePlanet),
        'CryoSleep': int(CryoSleep),
        'Destination': int(Destination),
        'Age': float(Age),
        'VIP': int(VIP),
        'RoomService': float(RoomService),
        'FoodCourt': float(FoodCourt),
        'ShoppingMall': float(ShoppingMall),
        'Spa': float(Spa),
        'VRDeck': float(VRDeck),
        'PassengerNo': int(PassengerNo),
        'F2': float(F2),
        'F3': float(F3),
        'LeasureBill': float(LeasureBill)
    }])
    
    pred_class = model.predict(new_data)[0]
    prob_true = model.predict_proba(new_data)[:, 1][0]
    prob_false = model.predict_proba(new_data)[:, 0][0]

    return f"Classe prédite : {pred_class} | Proba True : {prob_true:.3f} | Proba False : {prob_false:.3f}"

# Interface Gradio
interface = gr.Interface(
    fn=predict_transported,
    inputs=[
        gr.Number(label="HomePlanet (ex: 0=Earth, 1=Mars...)"),
        gr.Radio([0, 1], label="CryoSleep (0=Non, 1=Oui)"),
        gr.Number(label="Destination (ex: 0, 1, 2...)"),
        gr.Number(label="Age"),
        gr.Radio([0, 1], label="VIP (0=Non, 1=Oui)"),
        gr.Number(label="RoomService"),
        gr.Number(label="FoodCourt"),
        gr.Number(label="ShoppingMall"),
        gr.Number(label="Spa"),
        gr.Number(label="VRDeck"),
        gr.Number(label="PassengerNo"),
        gr.Number(label="F2"),
        gr.Number(label="F3"),
        gr.Number(label="LeasureBill")
    ],
    outputs="text",
    title="Prédiction de Transport d’un Passager Spatial",
    description="Entrez les informations du passager pour prédire s'il sera transporté ou non."
)

interface.launch()
