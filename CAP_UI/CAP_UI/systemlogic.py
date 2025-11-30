# system_logic.py

# Import your existing helper functions from the notebook
# (make sure you move them here from your .ipynb)
from notebook import user_input_to_vector, recommend_cbf_from_vector  

def get_recommendations(user_data):
    """
    user_data = {
        'season': 'spring',
        'oxygen_used': 'yes',
        'members': 'medium',
        'altitude': 'high'
    }
    """

    try:
        # Convert user input to vector
        user_vec = user_input_to_vector(user_data)

        # Get recommendations
        recommendations_top5 = recommend_cbf_from_vector(user_vec, top_n=5)
        recommendations_top1 = recommend_cbf_from_vector(user_vec, top_n=1)

        return {
            "top5": recommendations_top5,
            "top1": recommendations_top1
        }

    except ValueError as ve:
        return {"error": f"Invalid input: {ve}"}
    except Exception as e:
        return {"error": f"An error occurred: {e}"}
