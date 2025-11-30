from flask import Flask, render_template, request
from systemlogic import get_recommendations

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    results = {}
    if request.method == "POST":
        season = request.form["season"]
        oxygen = request.form["oxygen_used"]
        members = request.form["members"]
        altitude = request.form["altitude"]

        user_data = {
            "season": season,
            "oxygen_used": oxygen,
            "members": members,
            "altitude": altitude
        }

        results = get_recommendations(user_data)

    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)
