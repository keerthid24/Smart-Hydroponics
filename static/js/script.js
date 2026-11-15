 function checkHealth() {
    const fields = [
        "ph",
        "ec",
        "water_level",
        "temperature",
        "humidity",
        "water_temp"
    ];

    for (let field of fields) {
        const input = document.getElementById(field);

        if (!input || input.value.trim() === "") {
            document.getElementById("result").innerHTML =
                "Please enter all six sensor readings.";
            return;
        }

        if (!Number.isFinite(Number(input.value))) {
            document.getElementById("result").innerHTML =
                "Please enter valid numeric readings.";
            return;
        }
    }

    document.getElementById("sensorForm").submit();
}