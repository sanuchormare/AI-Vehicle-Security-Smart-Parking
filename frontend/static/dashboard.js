/* =========================================================
   AI SMART PARKING - ADMIN DASHBOARD
   dashboard.js
========================================================= */


/* =========================================================
   GLOBAL VARIABLES
========================================================= */

let allResidents = [];

let allVehicles = [];

let allGuestRequests = [];

let activeParkingRefreshTimer = null;

let dashboardStatsRefreshTimer = null;

let residentSearchTimer = null;

let vehicleSearchTimer = null;


/* =========================================================
   API BASE URL
========================================================= */

const API_BASE_URL = "";


/* =========================================================
   COMMON HELPERS
========================================================= */

function updateElement(
    elementId,
    value
) {

    const element =
        document.getElementById(
            elementId
        );


    if (element) {

        element.textContent =
            value ?? 0;

    }

}


/* =========================================================
   HTML ESCAPE
========================================================= */

function escapeHtml(
    value
) {

    return String(
        value === null ||
        value === undefined
            ? "-"
            : value
    )
    .replace(
        /&/g,
        "&amp;"
    )
    .replace(
        /</g,
        "&lt;"
    )
    .replace(
        />/g,
        "&gt;"
    )
    .replace(
        /"/g,
        "&quot;"
    )
    .replace(
        /'/g,
        "&#039;"
    );

}


/* =========================================================
   DATE / TIME FORMAT
========================================================= */

function formatDateTime(
    value
) {

    if (
        !value ||
        value === "null" ||
        value === "undefined"
    ) {

        return "-";

    }


    const date =
        new Date(value);


    if (
        Number.isNaN(
            date.getTime()
        )
    ) {

        return escapeHtml(
            value
        );

    }


    return escapeHtml(
        date.toLocaleString()
    );

}


/* =========================================================
   SAFE JSON REQUEST
========================================================= */

async function fetchJson(
    url,
    options = {}
) {

    const response =
        await fetch(
            url,
            {
                cache: "no-store",
                ...options
            }
        );


    let result = null;


    try {

        result =
            await response.json();

    }

    catch (error) {

        result = null;

    }


    if (!response.ok) {

        const message =
            result &&
            (
                result.message ||
                result.error
            )
                ? (
                    result.message ||
                    result.error
                )
                : `Request failed with status ${response.status}.`;


        throw new Error(
            message
        );

    }


    return result;

}


/* =========================================================
   ACTIVE SIDEBAR MENU
========================================================= */

function setActiveMenu(
    menuId
) {

    const menuLinks =
        document.querySelectorAll(
            ".menu-link"
        );


    menuLinks.forEach(
        function(link) {

            link.classList.remove(
                "active"
            );

        }
    );


    const activeMenu =
        document.getElementById(
            menuId
        );


    if (activeMenu) {

        activeMenu.classList.add(
            "active"
        );

    }

}


/* =========================================================
   DASHBOARD STATISTICS
========================================================= */

async function loadDashboardStats() {

    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/dashboard/stats`
            );


        const stats =
            result &&
            result.stats
                ? result.stats
                : result;


        if (!stats) {
            return;
        }


        updateElement(
            "totalResidents",
            stats.total_residents ?? 0
        );


        updateElement(
            "registeredVehicles",
            stats.registered_vehicles ?? 0
        );


        updateElement(
            "vehiclesInside",
            stats.vehicles_inside ?? 0
        );


        updateElement(
            "availableSlots",
            stats.available_slots ?? 0
        );


        updateElement(
            "occupiedSlots",
            stats.occupied_slots ?? 0
        );


        updateElement(
            "todayEntries",
            stats.today_entries ?? 0
        );


        updateElement(
            "todayExits",
            stats.today_exits ?? 0
        );


        updateElement(
            "parkingViolations",
            stats.parking_violations ?? 0
        );


        updateElement(
            "pendingRequests",
            stats.pending_guest_requests ?? 0
        );

    }

    catch (error) {

        console.error(
            "Dashboard statistics error:",
            error
        );

    }

}


/* =========================================================
   ADD RESIDENT MODAL
========================================================= */

function openResidentModal() {

    const modal =
        document.getElementById(
            "residentModal"
        );


    if (!modal) {
        return;
    }


    modal.classList.add(
        "show"
    );


    loadAvailableResidentSlots();

}


/* =========================================================
   CLOSE RESIDENT MODAL
========================================================= */

function closeResidentModal() {

    const modal =
        document.getElementById(
            "residentModal"
        );


    if (!modal) {
        return;
    }


    modal.classList.remove(
        "show"
    );


    const form =
        document.getElementById(
            "residentForm"
        );


    if (form) {

        form.reset();

    }


    const message =
        document.getElementById(
            "residentMessage"
        );


    if (message) {

        message.textContent =
            "";

        message.className =
            "resident-message";

    }

}


/* =========================================================
   MODAL OUTSIDE CLICK
========================================================= */

document.addEventListener(
    "click",
    function(event) {

        const modal =
            document.getElementById(
                "residentModal"
            );


        if (!modal) {
            return;
        }


        if (
            event.target === modal
        ) {

            closeResidentModal();

        }

    }
);


/* =========================================================
   LOAD AVAILABLE RESIDENT SLOTS
========================================================= */

async function loadAvailableResidentSlots() {

    const slotSelect =
        document.getElementById(
            "parkingSlot"
        );


    if (!slotSelect) {
        return;
    }


    slotSelect.innerHTML = `
        <option value="">
            Loading available slots...
        </option>
    `;


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/resident-slots`
            );


        const slots =
            Array.isArray(result)

                ? result

                : (
                    result &&
                    Array.isArray(
                        result.slots
                    )

                        ? result.slots

                        : []
                );


        if (
            slots.length === 0
        ) {

            slotSelect.innerHTML = `
                <option value="">
                    No available slots
                </option>
            `;

            return;

        }


        slotSelect.innerHTML = `
            <option value="">
                Select Parking Slot
            </option>
        `;


        slots.forEach(
            function(slot) {

                const option =
                    document.createElement(
                        "option"
                    );


                option.value =
                    slot.slot_id;


                option.textContent =
                    slot.slot_number ||
                    `Slot ${slot.slot_id}`;


                slotSelect.appendChild(
                    option
                );

            }
        );

    }

    catch (error) {

        console.error(
            "Available resident slots error:",
            error
        );


        slotSelect.innerHTML = `
            <option value="">
                Unable to load slots
            </option>
        `;

    }

}


/* =========================================================
   RESIDENT MESSAGE
========================================================= */

function showResidentMessage(
    message,
    type
) {

    const messageBox =
        document.getElementById(
            "residentMessage"
        );


    if (!messageBox) {
        return;
    }


    messageBox.textContent =
        message;


    messageBox.className =
        `resident-message ${type || ""}`;

}


/* =========================================================
   ADD RESIDENT
========================================================= */

async function addResident(
    event
) {

    event.preventDefault();


    const form =
        document.getElementById(
            "residentForm"
        );


    if (!form) {
        return;
    }


    const formData =
        new FormData(
            form
        );


    const data = {

        name:
            formData.get(
                "name"
            ),

        flat_number:
            formData.get(
                "flat_number"
            ),

        phone_number:
            formData.get(
                "phone_number"
            ),

        email:
            formData.get(
                "email"
            ),

        plate_number:
            formData.get(
                "plate_number"
            ),

        vehicle_type:
            formData.get(
                "vehicle_type"
            ),

        vehicle_model:
            formData.get(
                "vehicle_model"
            ),

        vehicle_color:
            formData.get(
                "vehicle_color"
            ),

        parking_slot_id:
            formData.get(
                "parking_slot_id"
            )

    };


    try {

        showResidentMessage(
            "Adding resident...",
            "loading"
        );


        const result =
            await fetchJson(
                `${API_BASE_URL}/api/residents`,
                {

                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify(
                            data
                        )

                }
            );


        showResidentMessage(
            result.message ||
            "Resident added successfully.",
            "success"
        );


        form.reset();


        await loadDashboardStats();


        setTimeout(
            function() {

                closeResidentModal();

                loadResidentsIfVisible();

            },
            1000
        );

    }

    catch (error) {

        console.error(
            "Add resident error:",
            error
        );


        showResidentMessage(
            error.message ||
            "Unable to add resident.",
            "error"
        );

    }

}


/* =========================================================
   LOAD RESIDENTS
========================================================= */

async function loadResidents() {

    const container =
        document.getElementById(
            "residents-list"
        );


    const count =
        document.getElementById(
            "residentCount"
        );


    if (!container) {
        return;
    }


    container.innerHTML = `
        <tr>

            <td
                colspan="8"
                class="loading-cell">

                Loading residents...

            </td>

        </tr>
    `;


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/residents`
            );


        if (
            Array.isArray(result)
        ) {

            allResidents =
                result;

        }

        else if (
            result &&
            Array.isArray(
                result.residents
            )
        ) {

            allResidents =
                result.residents;

        }

        else {

            allResidents = [];

        }


        if (count) {

            count.textContent =
                `${allResidents.length} Residents`;

        }


        renderResidents(
            allResidents
        );

    }

    catch (error) {

        console.error(
            "Residents loading error:",
            error
        );


        allResidents = [];


        if (count) {

            count.textContent =
                "0 Residents";

        }


        container.innerHTML = `
            <tr>

                <td
                    colspan="8"
                    class="error-cell">

                    Unable to load residents.

                </td>

            </tr>
        `;

    }

}


/* =========================================================
   FILTER RESIDENTS
========================================================= */

function filterResidents(
    searchText
) {

    const search =
        String(
            searchText || ""
        )
        .trim()
        .toLowerCase();


    if (!search) {

        renderResidents(
            allResidents
        );

        return;

    }


    const filteredResidents =
        allResidents.filter(
            function(resident) {

                return (

                    String(
                        resident.resident_name ||
                        resident.name ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        resident.flat_number ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        resident.phone_number ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        resident.email ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        resident.plate_number ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                );

            }
        );


    renderResidents(
        filteredResidents
    );

}


/* =========================================================
   RENDER RESIDENTS
========================================================= */

function renderResidents(
    residents
) {

    const container =
        document.getElementById(
            "residents-list"
        );


    if (!container) {
        return;
    }


    if (
        !Array.isArray(residents) ||
        residents.length === 0
    ) {

        container.innerHTML = `
            <tr>

                <td
                    colspan="8"
                    class="empty-cell">

                    No residents found.

                </td>

            </tr>
        `;

        return;

    }


    container.innerHTML =
        residents.map(
            function(resident) {

                const residentId =
                    escapeHtml(
                        resident.resident_id
                    );


                const name =
                    escapeHtml(
                        resident.resident_name ||
                        resident.name
                    );


                const flat =
                    escapeHtml(
                        resident.flat_number
                    );


                const phone =
                    escapeHtml(
                        resident.phone_number
                    );


                const email =
                    escapeHtml(
                        resident.email
                    );


                const plate =
                    escapeHtml(
                        resident.plate_number
                    );


                const vehicleType =
                    escapeHtml(
                        resident.vehicle_type
                    );


                const status =
                    String(
                        resident.status ||
                        "ACTIVE"
                    )
                    .toUpperCase();


                const statusClass =
                    status === "ACTIVE"
                        ? "active"
                        : "inactive";


                return `

                    <tr>

                        <td>
                            <strong>
                                ${residentId}
                            </strong>
                        </td>


                        <td>
                            <strong>
                                ${name}
                            </strong>
                        </td>


                        <td>
                            ${flat}
                        </td>


                        <td>
                            ${phone}
                        </td>


                        <td>
                            ${email}
                        </td>


                        <td>
                            <strong>
                                ${plate}
                            </strong>
                        </td>


                        <td>
                            ${vehicleType}
                        </td>


                        <td>

                            <span
                                class="status-badge ${statusClass}">

                                ${status}

                            </span>

                        </td>

                    </tr>

                `;

            }
        )
        .join("");

}


/* =========================================================
   DEACTIVATE RESIDENT
========================================================= */

async function deactivateResident(
    residentId
) {

    if (!residentId) {
        return;
    }


    const confirmed =
        window.confirm(
            "Are you sure you want to deactivate this resident?"
        );


    if (!confirmed) {
        return;
    }


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/residents/${residentId}`,
                {
                    method: "DELETE"
                }
            );


        alert(
            result.message ||
            "Resident deactivated successfully."
        );


        await loadResidents();

        await loadDashboardStats();

    }

    catch (error) {

        console.error(
            "Deactivate resident error:",
            error
        );


        alert(
            error.message ||
            "Unable to deactivate resident."
        );

    }

}


/* =========================================================
   LOAD RESIDENTS IF PAGE IS VISIBLE
========================================================= */

function loadResidentsIfVisible() {

    if (
        document.getElementById(
            "residents-list"
        )
    ) {

        loadResidents();

    }

}


/* =========================================================
   SHOW RESIDENTS PAGE
========================================================= */

async function showResidentsPage() {

    stopDashboardLiveRefresh();


    const main =
        document.querySelector(
            ".main"
        );


    if (!main) {
        return;
    }


    setActiveMenu(
        "residentsMenu"
    );


    main.innerHTML = `

        <div class="topbar">

            <div>

                <h1>
                    Residents
                </h1>

                <p>
                    Manage registered residents
                </p>

            </div>


            <div>

                <button
                    type="button"
                    id="openResidentBtn"
                    class="add-resident-btn">

                    + Add Resident

                </button>

            </div>

        </div>


        <div class="section residents-section">

            <div class="residents-header">

                <div>

                    <h2>
                        Resident Management
                    </h2>

                    <p>
                        View and manage registered residents.
                    </p>

                </div>


                <div
                    class="resident-count"
                    id="residentCount">

                    0 Residents

                </div>

            </div>


            <div class="resident-search">

                <input
                    type="text"
                    id="residentSearch"
                    placeholder="Search by name, flat, phone, email or vehicle number..."
                    autocomplete="off"
                >


                <button
                    type="button"
                    id="clearResidentSearch">

                    Clear

                </button>

            </div>


            <div class="table-wrapper">

                <table class="residents-table">

                    <thead>

                        <tr>

                            <th>
                                ID
                            </th>

                            <th>
                                Resident Name
                            </th>

                            <th>
                                Flat
                            </th>

                            <th>
                                Phone
                            </th>

                            <th>
                                Email
                            </th>

                            <th>
                                Vehicle Number
                            </th>

                            <th>
                                Vehicle Type
                            </th>

                            <th>
                                Status
                            </th>

                        </tr>

                    </thead>


                    <tbody id="residents-list">

                        <tr>

                            <td
                                colspan="8"
                                class="loading-cell">

                                Loading residents...

                            </td>

                        </tr>

                    </tbody>

                </table>

            </div>

        </div>

    `;


    const openButton =
        document.getElementById(
            "openResidentBtn"
        );


    if (openButton) {

        openButton.addEventListener(
            "click",
            openResidentModal
        );

    }


    const searchInput =
        document.getElementById(
            "residentSearch"
        );


    const clearButton =
        document.getElementById(
            "clearResidentSearch"
        );


    if (searchInput) {

        searchInput.addEventListener(
            "input",
            function() {

                clearTimeout(
                    residentSearchTimer
                );


                residentSearchTimer =
                    setTimeout(
                        function() {

                            filterResidents(
                                searchInput.value
                            );

                        },
                        200
                    );

            }
        );

    }


    if (clearButton) {

        clearButton.addEventListener(
            "click",
            function() {

                if (searchInput) {

                    searchInput.value =
                        "";

                    filterResidents(
                        ""
                    );

                    searchInput.focus();

                }

            }
        );

    }


    await loadResidents();

}
/* =========================================================
   VEHICLES
========================================================= */

async function loadVehicles() {

    const container =
        document.getElementById(
            "vehicles-list"
        );


    const count =
        document.getElementById(
            "vehicleCount"
        );


    if (!container) {
        return;
    }


    container.innerHTML = `
        <tr>

            <td
                colspan="8"
                class="loading-cell">

                Loading vehicles...

            </td>

        </tr>
    `;


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/vehicles`
            );


        if (Array.isArray(result)) {

            allVehicles =
                result;

        }

        else if (
            result &&
            Array.isArray(
                result.vehicles
            )
        ) {

            allVehicles =
                result.vehicles;

        }

        else {

            allVehicles = [];

        }


        if (count) {

            count.textContent =
                `${allVehicles.length} Vehicles`;

        }


        renderVehicles(
            allVehicles
        );

    }

    catch (error) {

        console.error(
            "Vehicles loading error:",
            error
        );


        allVehicles = [];


        if (count) {

            count.textContent =
                "0 Vehicles";

        }


        container.innerHTML = `
            <tr>

                <td
                    colspan="8"
                    class="error-cell">

                    Unable to load vehicles.

                </td>

            </tr>
        `;

    }

}


/* =========================================================
   FILTER VEHICLES
========================================================= */

function filterVehicles(
    searchText
) {

    const search =
        String(
            searchText || ""
        )
        .trim()
        .toLowerCase();


    if (!search) {

        renderVehicles(
            allVehicles
        );

        return;

    }


    const filteredVehicles =
        allVehicles.filter(
            function(vehicle) {

                return (

                    String(
                        vehicle.plate_number ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        vehicle.vehicle_model ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        vehicle.vehicle_type ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        vehicle.vehicle_color ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        vehicle.resident_name ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        vehicle.flat_number ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                );

            }
        );


    renderVehicles(
        filteredVehicles
    );

}


/* =========================================================
   RENDER VEHICLES
========================================================= */

function renderVehicles(
    vehicles
) {

    const container =
        document.getElementById(
            "vehicles-list"
        );


    if (!container) {
        return;
    }


    if (
        !Array.isArray(vehicles) ||
        vehicles.length === 0
    ) {

        container.innerHTML = `
            <tr>

                <td
                    colspan="8"
                    class="empty-cell">

                    No vehicles found.

                </td>

            </tr>
        `;

        return;

    }


    container.innerHTML =
        vehicles.map(
            function(vehicle) {

                const vehicleId =
                    escapeHtml(
                        vehicle.vehicle_id
                    );


                const plateNumber =
                    escapeHtml(
                        vehicle.plate_number
                    );


                const vehicleType =
                    escapeHtml(
                        vehicle.vehicle_type
                    );


                const model =
                    escapeHtml(
                        vehicle.vehicle_model
                    );


                const color =
                    escapeHtml(
                        vehicle.vehicle_color
                    );


                const residentName =
                    escapeHtml(
                        vehicle.resident_name
                    );


                const flatNumber =
                    escapeHtml(
                        vehicle.flat_number
                    );


                const status =
                    String(
                        vehicle.status ||
                        "ACTIVE"
                    )
                    .toUpperCase();


                const statusClass =
                    status === "ACTIVE"
                        ? "active"
                        : "inactive";


                return `

                    <tr>

                        <td>
                            <strong>
                                ${vehicleId}
                            </strong>
                        </td>


                        <td>
                            <strong>
                                ${plateNumber}
                            </strong>
                        </td>


                        <td>
                            ${vehicleType}
                        </td>


                        <td>
                            ${model}
                        </td>


                        <td>
                            ${color}
                        </td>


                        <td>
                            ${residentName}
                        </td>


                        <td>
                            ${flatNumber}
                        </td>


                        <td>

                            <span
                                class="status-badge ${statusClass}">

                                ${status}

                            </span>

                        </td>

                    </tr>

                `;

            }
        )
        .join("");

}


/* =========================================================
   SHOW VEHICLES PAGE
========================================================= */

async function showVehiclesPage() {

    const main =
        document.querySelector(
            ".main"
        );


    if (!main) {
        return;
    }


    setActiveMenu(
        "vehiclesMenu"
    );


    main.innerHTML = `

        <div class="topbar">

            <div>

                <h1>
                    Vehicles
                </h1>

                <p>
                    Manage registered resident vehicles
                </p>

            </div>

        </div>


        <div class="section vehicles-section">

            <div class="residents-header">

                <div>

                    <h2>
                        Vehicle Management
                    </h2>

                    <p>
                        View registered vehicles and their owners.
                    </p>

                </div>


                <div
                    class="resident-count"
                    id="vehicleCount">

                    0 Vehicles

                </div>

            </div>


            <div class="resident-search">

                <input
                    type="text"
                    id="vehicleSearch"
                    placeholder="Search by vehicle number, model, type, resident or flat..."
                    autocomplete="off"
                >


                <button
                    type="button"
                    id="clearVehicleSearch">

                    Clear

                </button>

            </div>


            <div class="table-wrapper">

                <table class="residents-table">

                    <thead>

                        <tr>

                            <th>
                                ID
                            </th>

                            <th>
                                Vehicle Number
                            </th>

                            <th>
                                Type
                            </th>

                            <th>
                                Model
                            </th>

                            <th>
                                Color
                            </th>

                            <th>
                                Resident
                            </th>

                            <th>
                                Flat
                            </th>

                            <th>
                                Status
                            </th>

                        </tr>

                    </thead>


                    <tbody id="vehicles-list">

                        <tr>

                            <td
                                colspan="8"
                                class="loading-cell">

                                Loading vehicles...

                            </td>

                        </tr>

                    </tbody>

                </table>

            </div>

        </div>

    `;


    const searchInput =
        document.getElementById(
            "vehicleSearch"
        );


    const clearButton =
        document.getElementById(
            "clearVehicleSearch"
        );


    if (searchInput) {

        searchInput.addEventListener(
            "input",
            function() {

                clearTimeout(
                    vehicleSearchTimer
                );


                vehicleSearchTimer =
                    setTimeout(
                        function() {

                            filterVehicles(
                                searchInput.value
                            );

                        },
                        200
                    );

            }
        );

    }


    if (clearButton) {

        clearButton.addEventListener(
            "click",
            function() {

                if (searchInput) {

                    searchInput.value =
                        "";

                    filterVehicles(
                        ""
                    );

                    searchInput.focus();

                }

            }
        );

    }


    await loadVehicles();

}


/* =========================================================
   GUEST REQUESTS
========================================================= */

async function loadGuestRequests() {

    const requestsContainer =
        document.getElementById(
            "guestRequests-list"
        );


    const requestCount =
        document.getElementById(
            "guestRequestCount"
        );


    if (!requestsContainer) {
        return;
    }


    requestsContainer.innerHTML = `
        <tr>

            <td
                colspan="9"
                class="loading-cell">

                Loading guest requests...

            </td>

        </tr>
    `;


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/guest-requests`
            );


        /*
         * Support both:
         *
         * [
         *     {...}
         * ]
         *
         * and:
         *
         * {
         *     success: true,
         *     guest_requests: [...]
         * }
         */


        if (Array.isArray(result)) {

            allGuestRequests =
                result;

        }

        else if (
            result &&
            Array.isArray(
                result.guest_requests
            )
        ) {

            allGuestRequests =
                result.guest_requests;

        }

        else if (
            result &&
            Array.isArray(
                result.requests
            )
        ) {

            allGuestRequests =
                result.requests;

        }

        else {

            allGuestRequests = [];

        }


        if (requestCount) {

            requestCount.textContent =
                `${allGuestRequests.length} Requests`;

        }


        renderGuestRequests(
            allGuestRequests
        );

    }

    catch (error) {

        console.error(
            "Guest requests loading error:",
            error
        );


        allGuestRequests = [];


        if (requestCount) {

            requestCount.textContent =
                "0 Requests";

        }


        requestsContainer.innerHTML = `
            <tr>

                <td
                    colspan="9"
                    class="error-cell">

                    Unable to load guest requests.

                </td>

            </tr>
        `;

    }

}


/* =========================================================
   FILTER GUEST REQUESTS
========================================================= */

function filterGuestRequests(
    searchText,
    statusFilter
) {

    const search =
        String(
            searchText || ""
        )
        .trim()
        .toLowerCase();


    const status =
        String(
            statusFilter || ""
        )
        .trim()
        .toUpperCase();


    const filteredRequests =
        allGuestRequests.filter(
            function(request) {

                const matchesSearch =
                    !search ||

                    String(
                        request.guest_name ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        request.guest_phone ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        request.plate_number ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        request.visiting_flat ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        request.resident_name ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        request.flat_number ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search)

                    ||

                    String(
                        request.approval_status ||
                        ""
                    )
                    .toLowerCase()
                    .includes(search);


                const matchesStatus =
                    !status ||

                    String(
                        request.approval_status ||
                        ""
                    )
                    .toUpperCase() ===
                    status;


                return (
                    matchesSearch &&
                    matchesStatus
                );

            }
        );


    renderGuestRequests(
        filteredRequests
    );

}


/* =========================================================
   GUEST REQUEST HTML ESCAPE
========================================================= */

function escapeGuestRequestHtml(
    value
) {

    return String(
        value === null ||
        value === undefined
            ? "-"
            : value
    )
    .replace(
        /&/g,
        "&amp;"
    )
    .replace(
        /</g,
        "&lt;"
    )
    .replace(
        />/g,
        "&gt;"
    )
    .replace(
        /"/g,
        "&quot;"
    )
    .replace(
        /'/g,
        "&#039;"
    );

}


/* =========================================================
   FORMAT GUEST APPROVAL TIME
========================================================= */

function formatGuestApprovalTime(
    value
) {

    if (
        !value ||
        value === "null"
    ) {

        return "-";

    }


    const date =
        new Date(value);


    if (
        Number.isNaN(
            date.getTime()
        )
    ) {

        return escapeGuestRequestHtml(
            value
        );

    }


    return escapeGuestRequestHtml(
        date.toLocaleString()
    );

}


/* =========================================================
   RENDER GUEST REQUESTS
========================================================= */

function renderGuestRequests(
    requests
) {

    const requestsContainer =
        document.getElementById(
            "guestRequests-list"
        );


    if (!requestsContainer) {
        return;
    }


    if (
        !Array.isArray(requests) ||
        requests.length === 0
    ) {

        requestsContainer.innerHTML = `
            <tr>

                <td
                    colspan="9"
                    class="empty-cell">

                    No guest requests found.

                </td>

            </tr>
        `;

        return;

    }


    requestsContainer.innerHTML =
        requests.map(
            function(request) {

                const requestId =
                    escapeGuestRequestHtml(
                        request.guest_request_id
                    );


                const guestName =
                    escapeGuestRequestHtml(
                        request.guest_name
                    );


                const guestPhone =
                    escapeGuestRequestHtml(
                        request.guest_phone
                    );


                const plateNumber =
                    escapeGuestRequestHtml(
                        request.plate_number
                    );


                const visitingFlat =
                    escapeGuestRequestHtml(
                        request.visiting_flat
                    );


                const residentName =
                    escapeGuestRequestHtml(
                        request.resident_name
                    );


                const status =
                    String(
                        request.approval_status ||
                        "PENDING"
                    )
                    .toUpperCase();


                const statusClass =
                    status === "APPROVED"
                        ? "approved"
                        : status === "REJECTED"
                            ? "rejected"
                            : "pending";


                const approvalTime =
                    formatGuestApprovalTime(
                        request.approval_time
                    );


                const remarks =
                    escapeGuestRequestHtml(
                        request.remarks
                    );


                return `

                    <tr>

                        <td>
                            <strong>
                                ${requestId}
                            </strong>
                        </td>


                        <td>
                            <strong>
                                ${guestName}
                            </strong>
                        </td>


                        <td>
                            ${guestPhone}
                        </td>


                        <td>
                            <strong>
                                ${plateNumber}
                            </strong>
                        </td>


                        <td>
                            ${visitingFlat}
                        </td>


                        <td>
                            ${residentName}
                        </td>


                        <td>

                            <span
                                class="guest-status-badge ${statusClass}">

                                ${escapeGuestRequestHtml(
                                    status
                                )}

                            </span>

                        </td>


                        <td>
                            ${approvalTime}
                        </td>


                        <td>
                            ${remarks}
                        </td>

                    </tr>

                `;

            }
        )
        .join("");

}


/* =========================================================
   SHOW GUEST REQUESTS PAGE
========================================================= */

async function showGuestRequestsPage() {

    const main =
        document.querySelector(
            ".main"
        );


    if (!main) {
        return;
    }


    setActiveMenu(
        "guestRequestsMenu"
    );


    main.innerHTML = `

        <div class="topbar">

            <div>

                <h1>
                    Guest Requests
                </h1>

                <p>
                    View guest visit requests and their approval status
                </p>

            </div>

        </div>


        <div class="section guest-requests-section">

            <div class="residents-header">

                <div>

                    <h2>
                        Guest Request Management
                    </h2>

                    <p>
                        View guest requests received from the database.
                    </p>

                </div>


                <div
                    class="resident-count"
                    id="guestRequestCount">

                    0 Requests

                </div>

            </div>


            <div class="resident-search">

                <input
                    type="text"
                    id="guestRequestSearch"
                    placeholder="Search by guest, phone, vehicle number, flat or resident..."
                    autocomplete="off"
                >


                <select
                    id="guestRequestStatusFilter">

                    <option value="">
                        All Status
                    </option>

                    <option value="PENDING">
                        Pending
                    </option>

                    <option value="APPROVED">
                        Approved
                    </option>

                    <option value="REJECTED">
                        Rejected
                    </option>

                </select>


                <button
                    type="button"
                    id="clearGuestRequestSearch">

                    Clear

                </button>

            </div>


            <div class="table-wrapper">

                <table class="residents-table">

                    <thead>

                        <tr>

                            <th>
                                Request ID
                            </th>

                            <th>
                                Guest
                            </th>

                            <th>
                                Phone
                            </th>

                            <th>
                                Vehicle Number
                            </th>

                            <th>
                                Visiting Flat
                            </th>

                            <th>
                                Resident
                            </th>

                            <th>
                                Status
                            </th>

                            <th>
                                Approval Time
                            </th>

                            <th>
                                Remarks
                            </th>

                        </tr>

                    </thead>


                    <tbody
                        id="guestRequests-list">

                        <tr>

                            <td
                                colspan="9"
                                class="loading-cell">

                                Loading guest requests...

                            </td>

                        </tr>

                    </tbody>

                </table>

            </div>

        </div>

    `;


    await loadGuestRequests();


    const searchInput =
        document.getElementById(
            "guestRequestSearch"
        );


    const statusFilter =
        document.getElementById(
            "guestRequestStatusFilter"
        );


    const clearButton =
        document.getElementById(
            "clearGuestRequestSearch"
        );


    if (searchInput) {

        searchInput.addEventListener(
            "input",
            function() {

                filterGuestRequests(
                    searchInput.value,
                    statusFilter
                        ? statusFilter.value
                        : ""
                );

            }
        );

    }


    if (statusFilter) {

        statusFilter.addEventListener(
            "change",
            function() {

                filterGuestRequests(
                    searchInput
                        ? searchInput.value
                        : "",
                    statusFilter.value
                );

            }
        );

    }


    if (clearButton) {

        clearButton.addEventListener(
            "click",
            function() {

                if (searchInput) {

                    searchInput.value =
                        "";

                }


                if (statusFilter) {

                    statusFilter.value =
                        "";

                }


                filterGuestRequests(
                    "",
                    ""
                );


                if (searchInput) {

                    searchInput.focus();

                }

            }
        );

    }

}


/* =========================================================
   ACTIVE PARKING
========================================================= */

async function loadActiveParkingVehicles() {

    const list =
        document.getElementById(
            "activeParkingList"
        );


    const count =
        document.getElementById(
            "activeParkingCount"
        );


    if (!list) {
        return;
    }


    list.innerHTML = `
        <tr>

            <td
                colspan="8"
                class="loading-cell">

                Loading currently parked vehicles...

            </td>

        </tr>
    `;


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/active-parking`
            );


        const vehicles =
            Array.isArray(result)

                ? result

                : (
                    result &&
                    Array.isArray(
                        result.vehicles
                    )

                        ? result.vehicles

                        : []
                );


        if (count) {

            count.textContent =
                vehicles.length;

        }


        if (
            vehicles.length === 0
        ) {

            list.innerHTML = `
                <tr>

                    <td
                        colspan="8"
                        class="empty-parking-message">

                        No vehicles are currently parked.

                    </td>

                </tr>
            `;

            return;

        }


        list.innerHTML =
            vehicles.map(
                function(vehicle) {

                    const plate =
                        escapeHtml(
                            vehicle.plate_number
                        );


                    const type =
                        escapeHtml(
                            vehicle.vehicle_type
                        );


                    const category =
                        String(
                            vehicle.category ||
                            vehicle.slot_category ||
                            "UNKNOWN"
                        )
                        .toUpperCase();


                    const owner =
                        vehicle.category ===
                        "RESIDENT"

                            ? escapeHtml(
                                vehicle.resident_name
                            )

                            : escapeHtml(
                                vehicle.guest_name
                            );


                    const flat =
                        vehicle.category ===
                        "RESIDENT"

                            ? escapeHtml(
                                vehicle.flat_number
                            )

                            : escapeHtml(
                                vehicle.visiting_flat
                            );


                    const slot =
                        escapeHtml(
                            vehicle.slot_number
                        );


                    const entryTime =
                        formatDateTime(
                            vehicle.entry_time
                        );


                    return `

                        <tr>

                            <td>
                                <strong>
                                    ${plate}
                                </strong>
                            </td>


                            <td>
                                ${type}
                            </td>


                            <td>

                                <span
                                    class="
                                        active-parking-category
                                        ${category.toLowerCase()}
                                    ">

                                    ${category}

                                </span>

                            </td>


                            <td>
                                ${owner}
                            </td>


                            <td>
                                ${flat}
                            </td>


                            <td>

                                <span
                                    class="slot-badge">

                                    ${slot}

                                </span>

                            </td>


                            <td>
                                ${entryTime}
                            </td>


                            <td>

                                <span
                                    class="status-badge active">

                                    ACTIVE

                                </span>

                            </td>

                        </tr>

                    `;

                }
            )
            .join("");

    }

    catch (error) {

        console.error(
            "Active parking loading error:",
            error
        );


        if (count) {

            count.textContent =
                "0";

        }


        list.innerHTML = `
            <tr>

                <td
                    colspan="8"
                    class="error-cell">

                    Unable to load currently parked vehicles.

                </td>

            </tr>
        `;

    }

}
// ============================================================
// DASHBOARD HOME PAGE
// ============================================================

let dashboardHomeMarkup = "";


function showDashboardPage() {

    const main =
        document.querySelector(".main");


    if (!main) {
        return;
    }


    stopDashboardLiveRefresh();


    if (dashboardHomeMarkup) {

        main.innerHTML =
            dashboardHomeMarkup;

    }


    setActiveMenu("dashboardMenu");


    loadDashboardStats();

    loadActiveParkingVehicles();


    startDashboardLiveRefresh();

}



// ============================================================
// DASHBOARD LIVE REFRESH
// ============================================================

function startDashboardLiveRefresh() {

    stopDashboardLiveRefresh();


    dashboardStatsRefreshTimer =
        setInterval(
            function() {

                loadDashboardStats();

            },
            10000
        );


    activeParkingRefreshTimer =
        setInterval(
            function() {

                loadActiveParkingVehicles();

            },
            5000
        );

}



function stopDashboardLiveRefresh() {

    if (
        dashboardStatsRefreshTimer !== null
    ) {

        clearInterval(
            dashboardStatsRefreshTimer
        );

        dashboardStatsRefreshTimer =
            null;

    }


    if (
        activeParkingRefreshTimer !== null
    ) {

        clearInterval(
            activeParkingRefreshTimer
        );

        activeParkingRefreshTimer =
            null;

    }

}



// ============================================================
// PARKING MANAGEMENT
// ============================================================

async function showParkingManagementPage() {

    stopDashboardLiveRefresh();


    const main =
        document.querySelector(".main");


    if (!main) {
        return;
    }


    setActiveMenu(
        "parkingManagementMenu"
    );


    main.innerHTML = `

        <div class="page-header">

            <div>

                <h2>
                    Parking Management
                </h2>

                <p>
                    Monitor parking slots and
                    current occupancy.
                </p>

            </div>

        </div>


        <div
            id="parkingManagementPage"
            class="parking-management-page"
            style="display:block;"
        >

            <div
                id="parkingManagementContent"
                class="parking-management-content"
            >

                <div class="loading-cell">

                    Loading parking management...

                </div>

            </div>

        </div>

    `;


    await loadParkingManagement();

}



async function loadParkingManagement() {

    const content =
        document.getElementById(
            "parkingManagementContent"
        );


    if (!content) {
        return;
    }


    content.innerHTML = `

        <div class="loading-cell">

            Loading parking slots...

        </div>

    `;


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/parking-management`
            );


        const data =
            result || {};


        if (
            data.success === false
        ) {

            throw new Error(
                data.message ||
                data.error ||
                "Unable to load parking management."
            );

        }


        const summary =
            data.summary || {};


        const slots =
            Array.isArray(data.slots)
                ? data.slots
                : [];


        renderParkingManagement(
            content,
            summary,
            slots
        );

    }

    catch (error) {

        console.error(
            "Parking management loading error:",
            error
        );


        content.innerHTML = `

            <div class="error-cell">

                Unable to load parking management data.

            </div>

        `;

    }

}



function renderParkingManagement(
    container,
    summary,
    slots
) {

    const totalSlots =
        Number(
            summary.total_slots || 0
        );


    const availableSlots =
        Number(
            summary.available_slots || 0
        );


    const occupiedSlots =
        Number(
            summary.occupied_slots || 0
        );


    const residentSlots =
        Number(
            summary.resident_slots || 0
        );


    const guestSlots =
        Number(
            summary.guest_slots || 0
        );


    container.innerHTML = `

        <div class="parking-summary-grid">

            <div class="parking-summary-card">

                <span>
                    Total Slots
                </span>

                <strong>
                    ${totalSlots}
                </strong>

            </div>


            <div class="parking-summary-card">

                <span>
                    Available
                </span>

                <strong>
                    ${availableSlots}
                </strong>

            </div>


            <div class="parking-summary-card">

                <span>
                    Occupied
                </span>

                <strong>
                    ${occupiedSlots}
                </strong>

            </div>


            <div class="parking-summary-card">

                <span>
                    Resident Slots
                </span>

                <strong>
                    ${residentSlots}
                </strong>

            </div>


            <div class="parking-summary-card">

                <span>
                    Guest Slots
                </span>

                <strong>
                    ${guestSlots}
                </strong>

            </div>

        </div>


        <div class="table-card">

            <div class="table-header">

                <div>

                    <h3>
                        Parking Slots
                    </h3>

                    <p>
                        Current slot availability
                        and occupancy.
                    </p>

                </div>

            </div>


            <div class="table-wrapper">

                <table>

                    <thead>

                        <tr>

                            <th>
                                Slot
                            </th>

                            <th>
                                Type
                            </th>

                            <th>
                                Category
                            </th>

                            <th>
                                Status
                            </th>

                            <th>
                                Vehicle
                            </th>

                            <th>
                                Vehicle Type
                            </th>

                            <th>
                                Entry Time
                            </th>

                        </tr>

                    </thead>


                    <tbody>

                        ${
                            slots.length === 0

                                ? `

                                    <tr>

                                        <td
                                            colspan="7"
                                            class="empty-cell"
                                        >

                                            No parking slots
                                            found.

                                        </td>

                                    </tr>

                                  `

                                : slots.map(
                                    function(slot) {

                                        const slotNumber =
                                            escapeHtml(
                                                slot.slot_number
                                            );


                                        const slotType =
                                            escapeHtml(
                                                slot.slot_type
                                            );


                                        const category =
                                            escapeHtml(
                                                String(
                                                    slot.slot_category ||
                                                    ""
                                                )
                                                .toUpperCase()
                                            );


                                        const status =
                                            String(
                                                slot.status ||
                                                "UNKNOWN"
                                            )
                                            .toUpperCase();


                                        const plate =
                                            escapeHtml(
                                                slot.plate_number ||
                                                "-"
                                            );


                                        const vehicleType =
                                            escapeHtml(
                                                slot.vehicle_type ||
                                                "-"
                                            );


                                        const entryTime =
                                            slot.entry_time
                                                ? formatDateTime(
                                                    slot.entry_time
                                                )
                                                : "-";


                                        const statusClass =
                                            status
                                                .toLowerCase();


                                        return `

                                            <tr>

                                                <td>

                                                    <strong>
                                                        ${slotNumber}
                                                    </strong>

                                                </td>


                                                <td>
                                                    ${slotType}
                                                </td>


                                                <td>
                                                    ${category || "-"}
                                                </td>


                                                <td>

                                                    <span
                                                        class="
                                                            status-badge
                                                            ${statusClass}
                                                        "
                                                    >

                                                        ${status}

                                                    </span>

                                                </td>


                                                <td>
                                                    ${plate}
                                                </td>


                                                <td>
                                                    ${vehicleType}
                                                </td>


                                                <td>
                                                    ${entryTime}
                                                </td>

                                            </tr>

                                        `;

                                    }
                                )
                                .join("")
                        }

                    </tbody>

                </table>

            </div>

        </div>

    `;

}



// ============================================================
// ENTRY / EXIT RECORDS
// ============================================================

async function showEntryExitRecordsPage() {

    stopDashboardLiveRefresh();


    const main =
        document.querySelector(".main");


    if (!main) {
        return;
    }


    setActiveMenu(
        "entryExitRecordsMenu"
    );


    main.innerHTML = `

        <div class="page-header">

            <div>

                <h2>
                    Entry & Exit Records
                </h2>

                <p>
                    View vehicle entry and exit
                    activity.
                </p>

            </div>

        </div>


        <div
            id="entryExitRecordsContent"
            class="table-card"
        >

            <div class="loading-cell">

                Loading entry and exit records...

            </div>

        </div>

    `;


    await loadEntryExitRecords();

}



async function loadEntryExitRecords() {

    const content =
        document.getElementById(
            "entryExitRecordsContent"
        );


    if (!content) {
        return;
    }


    try {

        const result = await fetchJson("/api/entry-exit", { cache: "no-store" });


        const records =
            Array.isArray(result)

                ? result

                : (
                    result &&
                    Array.isArray(result.records)

                        ? result.records

                        : []
                );


        renderEntryExitRecords(
            content,
            records
        );

    }

    catch (error) {

        console.error(
            "Entry exit records loading error:",
            error
        );


        content.innerHTML = `

            <div class="error-cell">

                Unable to load entry and exit records.

            </div>

        `;

    }

}



function renderEntryExitRecords(
    container,
    records
) {

    container.innerHTML = `

        <div class="table-header">

            <div>

                <h3>
                    Entry & Exit Records
                </h3>

                <p>
                    Vehicle movement history.
                </p>

            </div>

        </div>


        <div class="table-wrapper">

            <table>

                <thead>

                    <tr>

                        <th>
                            Plate Number
                        </th>

                        <th>
                            Category
                        </th>

                        <th>
                            Vehicle Type
                        </th>

                        <th>
                            Slot
                        </th>

                        <th>
                            Entry Time
                        </th>

                        <th>
                            Exit Time
                        </th>

                        <th>
                            Duration
                        </th>

                        <th>
                            Status
                        </th>

                    </tr>

                </thead>


                <tbody>

                    ${
                        records.length === 0

                            ? `

                                <tr>

                                    <td
                                        colspan="8"
                                        class="empty-cell"
                                    >

                                        No entry or exit
                                        records found.

                                    </td>

                                </tr>

                              `

                            : records.map(
                                function(record) {

                                    const plate =
                                        escapeHtml(
                                            record.plate_number ||
                                            "-"
                                        );


                                    const category =
                                        escapeHtml(
                                            String(
                                                record.category ||
                                                "-"
                                            )
                                            .toUpperCase()
                                        );


                                    const vehicleType =
                                        escapeHtml(
                                            record.vehicle_type ||
                                            "-"
                                        );


                                    const slot =
                                        escapeHtml(
                                            record.slot_number ||
                                            record.slot_id ||
                                            "-"
                                        );


                                    const entryTime =
                                        record.entry_time
                                            ? formatDateTime(
                                                record.entry_time
                                            )
                                            : "-";


                                    const exitTime =
                                        record.exit_time
                                            ? formatDateTime(
                                                record.exit_time
                                            )
                                            : "-";


                                    const duration =
                                        escapeHtml(
                                            record.duration ||
                                            "-"
                                        );


                                    const status =
                                        String(
                                            record.parking_status ||
                                            record.status ||
                                            "-"
                                        )
                                        .toUpperCase();


                                    return `

                                        <tr>

                                            <td>

                                                <strong>
                                                    ${plate}
                                                </strong>

                                            </td>


                                            <td>
                                                ${category}
                                            </td>


                                            <td>
                                                ${vehicleType}
                                            </td>


                                            <td>
                                                ${slot}
                                            </td>


                                            <td>
                                                ${entryTime}
                                            </td>


                                            <td>
                                                ${exitTime}
                                            </td>


                                            <td>
                                                ${duration}
                                            </td>


                                            <td>

                                                <span
                                                    class="
                                                        status-badge
                                                        ${status.toLowerCase()}
                                                    "
                                                >

                                                    ${status}

                                                </span>

                                            </td>

                                        </tr>

                                    `;

                                }
                            )
                            .join("")
                    }

                </tbody>

            </table>

        </div>

    `;

}



// ============================================================
// PARKING VIOLATIONS
// ============================================================

async function showParkingViolationsPage() {

    stopDashboardLiveRefresh();


    const main =
        document.querySelector(".main");


    if (!main) {
        return;
    }


    setActiveMenu(
        "parkingViolationsMenu"
    );


    main.innerHTML = `

        <div class="page-header">

            <div>

                <h2>
                    Parking Violations
                </h2>

                <p>
                    Review and manage parking
                    violation records.
                </p>

            </div>

        </div>


        <div
            id="parkingViolationsContent"
            class="table-card"
        >

            <div class="loading-cell">

                Loading parking violations...

            </div>

        </div>

    `;


    await loadParkingViolations();

}



async function loadParkingViolations() {

    const content =
        document.getElementById(
            "parkingViolationsContent"
        );


    if (!content) {
        return;
    }


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/parking-violations`
            );


        const violations =
            Array.isArray(result)

                ? result

                : (
                    result &&
                    Array.isArray(
                        result.violations
                    )

                        ? result.violations

                        : []
                );


        renderParkingViolations(
            content,
            violations
        );

    }

    catch (error) {

        console.error(
            "Parking violations loading error:",
            error
        );


        content.innerHTML = `

            <div class="error-cell">

                Unable to load parking violations.

            </div>

        `;

    }

}



function renderParkingViolations(
    container,
    violations
) {
    container.innerHTML = `
        <div class="table-header">
            <div>
                <h3>Parking Violations</h3>
                <p>Recorded parking violations and resolution status.</p>
            </div>
        </div>

        <div class="table-wrapper">
            <table>
                <thead>
                    <tr>
                        <th>ID</th>
                        <th>Plate Number</th>
                        <th>Violation</th>
                        <th>Description</th>
                        <th>Date</th>
                        <th>Status</th>
                        <th>Action</th>
                    </tr>
                </thead>

                <tbody>
                    ${
                        violations.length === 0
                            ? `
                                <tr>
                                    <td colspan="7" class="empty-cell">
                                        No parking violations found.
                                    </td>
                                </tr>
                              `
                            : violations.map(function (violation) {
                                const id =
                                    violation.violation_id ??
                                    violation.id ??
                                    "";

                                const plate = escapeHtml(
                                    violation.plate_number || "-"
                                );

                                const violationType = escapeHtml(
                                    violation.violation_type ||
                                    violation.type ||
                                    "-"
                                );

                                // Build description from actual API fields.
                                const descriptionText =
                                    violation.description ||
                                    [
                                        violation.assigned_slot_id != null
                                            ? `Assigned slot: ${violation.assigned_slot_id}`
                                            : null,

                                        violation.actual_slot_id != null
                                            ? `Detected slot: ${violation.actual_slot_id}`
                                            : null,

                                        violation.boundary_coverage != null
                                            ? `Boundary coverage: ${violation.boundary_coverage}%`
                                            : null,

                                        violation.confidence != null
                                            ? `Confidence: ${(Number(violation.confidence) * 100).toFixed(2)}%`
                                            : null
                                    ]
                                    .filter(Boolean)
                                    .join(" | ");

                                const description = escapeHtml(
                                    descriptionText || "-"
                                );

                                // The database column is detected_at.
                                const violationDate =
                                    violation.detected_at ||
                                    violation.created_at ||
                                    violation.violation_time ||
                                    violation.date;

                                const date = violationDate
                                    ? escapeHtml(
                                        formatDateTime(violationDate)
                                    )
                                    : "-";

                                const status = String(
                                    violation.status || "OPEN"
                                )
                                .trim()
                                .toUpperCase();

                                const action =
                                    status === "RESOLVED"
                                        ? `
                                            <span class="status-badge resolved">
                                                RESOLVED
                                            </span>
                                          `
                                        : `
                                            <button
                                                type="button"
                                                class="btn btn-small"
                                                onclick="resolveParkingViolation(${Number(id)})"
                                            >
                                                Resolve
                                            </button>
                                          `;

                                return `
                                    <tr>
                                        <td>${escapeHtml(id)}</td>

                                        <td>
                                            <strong>${plate}</strong>
                                        </td>

                                        <td>${violationType}</td>

                                        <td>${description}</td>

                                        <td>${date}</td>

                                        <td>
                                            <span class="status-badge ${status.toLowerCase()}">
                                                ${escapeHtml(status)}
                                            </span>
                                        </td>

                                        <td>${action}</td>
                                    </tr>
                                `;
                            }).join("")
                    }
                </tbody>
            </table>
        </div>
    `;
}



async function resolveParkingViolation(
    violationId
) {

    if (!violationId) {
        return;
    }


    const confirmed =
        window.confirm(
            "Mark this parking violation as resolved?"
        );


    if (!confirmed) {
        return;
    }


    try {

        const response =
            await fetch(
                `${API_BASE_URL}/api/parking-violations/${violationId}/resolve`,
                {
                    method: "PUT",
                    headers: {
                        "Content-Type":
                            "application/json"
                    }
                }
            );


        const data =
            await response.json()
                .catch(
                    function() {
                        return {};
                    }
                );


        if (!response.ok) {

            throw new Error(
                data.message ||
                data.error ||
                "Unable to resolve violation."
            );

        }


        await loadParkingViolations();

    }

    catch (error) {

        console.error(
            "Resolve violation error:",
            error
        );


        window.alert(
            error.message ||
            "Unable to resolve parking violation."
        );

    }

}
// ============================================================
// ANALYTICS & FORECASTING
// ============================================================

async function showAnalyticsPage() {

    stopDashboardLiveRefresh();


    const main =
        document.querySelector(".main");


    if (!main) {
        return;
    }


    setActiveMenu(
        "analyticsForecastingMenu"
    );


    main.innerHTML = `

        <div class="page-header">

            <div>

                <h2>
                    Analytics & Forecasting
                </h2>

                <p>
                    View parking usage and
                    occupancy analytics.
                </p>

            </div>

        </div>


        <div
            id="analyticsContent"
            class="analytics-content"
        >

            <div class="loading-cell">

                Loading analytics...

            </div>

        </div>

    `;


    await loadAnalytics();

}



async function loadAnalytics() {

    const content =
        document.getElementById(
            "analyticsContent"
        );


    if (!content) {
        return;
    }


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/analytics`
            );


        const data =
            result || {};


        if (
            data.success === false
        ) {

            throw new Error(
                data.message ||
                data.error ||
                "Unable to load analytics."
            );

        }


        renderAnalytics(
            content,
            data
        );

    }

    catch (error) {

        console.error(
            "Analytics loading error:",
            error
        );


        content.innerHTML = `

            <div class="error-cell">

                Unable to load analytics data.

            </div>

        `;

    }

}



function renderAnalytics(
    container,
    data
) {

    const summary =
        data.summary || {};


    const todayEntries =
        Number(
            summary.today_entries ||
            data.today_entries ||
            0
        );


    const todayExits =
        Number(
            summary.today_exits ||
            data.today_exits ||
            0
        );


    const currentlyInside =
        Number(
            summary.currently_inside ||
            data.currently_inside ||
            0
        );


    const averageDuration =
        summary.average_duration ||
        data.average_duration ||
        "0";


    const peakHour =
        summary.peak_hour ||
        data.peak_hour ||
        "-";


    container.innerHTML = `

        <div class="analytics-grid">

            <div class="analytics-card">

                <span>
                    Today's Entries
                </span>

                <strong>
                    ${todayEntries}
                </strong>

            </div>


            <div class="analytics-card">

                <span>
                    Today's Exits
                </span>

                <strong>
                    ${todayExits}
                </strong>

            </div>


            <div class="analytics-card">

                <span>
                    Currently Inside
                </span>

                <strong>
                    ${currentlyInside}
                </strong>

            </div>


            <div class="analytics-card">

                <span>
                    Average Parking Duration
                </span>

                <strong>
                    ${escapeHtml(
                        String(averageDuration)
                    )}
                </strong>

            </div>


            <div class="analytics-card">

                <span>
                    Peak Hour
                </span>

                <strong>
                    ${escapeHtml(
                        String(peakHour)
                    )}
                </strong>

            </div>

        </div>


        <div class="table-card">

            <div class="table-header">

                <div>

                    <h3>
                        Daily Parking Activity
                    </h3>

                    <p>
                        Recent entry and exit
                        activity.
                    </p>

                </div>

            </div>


            <div class="table-wrapper">

                <table>

                    <thead>

                        <tr>

                            <th>
                                Date
                            </th>

                            <th>
                                Entries
                            </th>

                            <th>
                                Exits
                            </th>

                            <th>
                                Peak Occupancy
                            </th>

                        </tr>

                    </thead>


                    <tbody>

                        ${
                            Array.isArray(
                                data.daily
                            ) &&
                            data.daily.length > 0

                                ? data.daily.map(
                                    function(day) {

                                        return `

                                            <tr>

                                                <td>
                                                    ${escapeHtml(
                                                        day.date ||
                                                        "-"
                                                    )}
                                                </td>

                                                <td>
                                                    ${Number(
                                                        day.entries || 0
                                                    )}
                                                </td>

                                                <td>
                                                    ${Number(
                                                        day.exits || 0
                                                    )}
                                                </td>

                                                <td>
                                                    ${Number(
                                                        day.peak_occupancy ||
                                                        0
                                                    )}
                                                </td>

                                            </tr>

                                        `;

                                    }
                                )
                                .join("")

                                : `

                                    <tr>

                                        <td
                                            colspan="4"
                                            class="empty-cell"
                                        >

                                            No analytics data
                                            available.

                                        </td>

                                    </tr>

                                  `
                        }

                    </tbody>

                </table>

            </div>

        </div>

    `;

}



// ============================================================
// REPORTS
// ============================================================

async function showReportsPage() {

    stopDashboardLiveRefresh();


    const main =
        document.querySelector(".main");


    if (!main) {
        return;
    }


    setActiveMenu(
        "reportsMenu"
    );


    main.innerHTML = `

        <div class="page-header">

            <div>

                <h2>
                    Reports
                </h2>

                <p>
                    Generate parking activity
                    reports.
                </p>

            </div>

        </div>


        <div class="report-controls">

            <div class="form-group">

                <label for="reportFromDate">
                    From Date
                </label>

                <input
                    type="date"
                    id="reportFromDate"
                >

            </div>


            <div class="form-group">

                <label for="reportToDate">
                    To Date
                </label>

                <input
                    type="date"
                    id="reportToDate"
                >

            </div>


            <div class="form-group report-button-group">

                <button
                    type="button"
                    class="btn btn-primary"
                    id="generateReportButton"
                >

                    Generate Report

                </button>

            </div>

        </div>


        <div
            id="reportContent"
            class="table-card"
        >

            <div class="empty-cell">

                Select dates and generate a report.

            </div>

        </div>

    `;


    const generateButton =
        document.getElementById(
            "generateReportButton"
        );


    if (generateButton) {

        generateButton.addEventListener(
            "click",
            generateReport
        );

    }

}



async function generateReport() {

    const fromDate =
        document.getElementById(
            "reportFromDate"
        )?.value;


    const toDate =
        document.getElementById(
            "reportToDate"
        )?.value;


    const content =
        document.getElementById(
            "reportContent"
        );


    if (!content) {
        return;
    }


    if (!fromDate || !toDate) {

        window.alert(
            "Please select both From Date and To Date."
        );

        return;

    }


    if (fromDate > toDate) {

        window.alert(
            "From Date cannot be after To Date."
        );

        return;

    }


    content.innerHTML = `

        <div class="loading-cell">

            Generating report...

        </div>

    `;


    try {

        const result =
            await fetchJson(
                `${API_BASE_URL}/api/reports?from_date=${encodeURIComponent(fromDate)}&to_date=${encodeURIComponent(toDate)}`
            );


        const data =
            result || {};


        if (
            data.success === false
        ) {

            throw new Error(
                data.message ||
                data.error ||
                "Unable to generate report."
            );

        }


        renderReport(
            content,
            data
        );

    }

    catch (error) {

        console.error(
            "Report generation error:",
            error
        );


        content.innerHTML = `

            <div class="error-cell">

                Unable to generate report.

            </div>

        `;

    }

}



function renderReport(
    container,
    data
) {

    const summary =
        data.summary || {};


    const records =
        Array.isArray(data.records)
            ? data.records
            : [];


    container.innerHTML = `

        <div class="table-header">

            <div>

                <h3>
                    Parking Report
                </h3>

                <p>

                    ${escapeHtml(
                        String(
                            data.from_date ||
                            "-"
                        )
                    )}

                    to

                    ${escapeHtml(
                        String(
                            data.to_date ||
                            "-"
                        )
                    )}

                </p>

            </div>

        </div>


        <div class="analytics-grid">

            <div class="analytics-card">

                <span>
                    Total Entries
                </span>

                <strong>
                    ${Number(
                        summary.total_entries || 0
                    )}
                </strong>

            </div>


            <div class="analytics-card">

                <span>
                    Total Exits
                </span>

                <strong>
                    ${Number(
                        summary.total_exits || 0
                    )}
                </strong>

            </div>


            <div class="analytics-card">

                <span>
                    Completed Records
                </span>

                <strong>
                    ${Number(
                        summary.completed_records || 0
                    )}
                </strong>

            </div>

        </div>


        <div class="table-wrapper">

            <table>

                <thead>

                    <tr>

                        <th>
                            Plate Number
                        </th>

                        <th>
                            Category
                        </th>

                        <th>
                            Slot
                        </th>

                        <th>
                            Entry Time
                        </th>

                        <th>
                            Exit Time
                        </th>

                        <th>
                            Duration
                        </th>

                    </tr>

                </thead>


                <tbody>

                    ${
                        records.length === 0

                            ? `

                                <tr>

                                    <td
                                        colspan="6"
                                        class="empty-cell"
                                    >

                                        No records found
                                        for the selected
                                        period.

                                    </td>

                                </tr>

                              `

                            : records.map(
                                function(record) {

                                    return `

                                        <tr>

                                            <td>

                                                <strong>
                                                    ${escapeHtml(
                                                        record.plate_number ||
                                                        "-"
                                                    )}
                                                </strong>

                                            </td>


                                            <td>
                                                ${escapeHtml(
                                                    String(
                                                        record.category ||
                                                        "-"
                                                    )
                                                    .toUpperCase()
                                                )}
                                            </td>


                                            <td>
                                                ${escapeHtml(
                                                    record.slot_number ||
                                                    record.slot_id ||
                                                    "-"
                                                )}
                                            </td>


                                            <td>
                                                ${
                                                    record.entry_time
                                                        ? formatDateTime(
                                                            record.entry_time
                                                        )
                                                        : "-"
                                                }
                                            </td>


                                            <td>
                                                ${
                                                    record.exit_time
                                                        ? formatDateTime(
                                                            record.exit_time
                                                        )
                                                        : "-"
                                                }
                                            </td>


                                            <td>
                                                ${escapeHtml(
                                                    record.duration ||
                                                    "-"
                                                )}
                                            </td>

                                        </tr>

                                    `;

                                }
                            )
                            .join("")
                    }

                </tbody>

            </table>

        </div>

    `;

}



// ============================================================
// ADMIN SETTINGS
// ============================================================

function showAdminSettingsPage() {

    stopDashboardLiveRefresh();


    const main =
        document.querySelector(".main");


    if (!main) {
        return;
    }


    setActiveMenu(
        "adminSettingsMenu"
    );


    main.innerHTML = `

        <div class="page-header">

            <div>

                <h2>
                    Admin Settings
                </h2>

                <p>
                    Manage administrator account
                    settings.
                </p>

            </div>

        </div>


        <div class="settings-grid">

            <div class="table-card">

                <div class="table-header">

                    <div>

                        <h3>
                            Change Password
                        </h3>

                        <p>
                            Update your administrator
                            password.
                        </p>

                    </div>

                </div>


                <form id="changePasswordForm">

                    <div class="form-group">

                        <label
                            for="currentPassword"
                        >

                            Current Password

                        </label>

                        <input
                            type="password"
                            id="currentPassword"
                            name="current_password"
                            required
                        >

                    </div>


                    <div class="form-group">

                        <label
                            for="newPassword"
                        >

                            New Password

                        </label>

                        <input
                            type="password"
                            id="newPassword"
                            name="new_password"
                            required
                            minlength="6"
                        >

                    </div>


                    <div class="form-group">

                        <label
                            for="confirmPassword"
                        >

                            Confirm New Password

                        </label>

                        <input
                            type="password"
                            id="confirmPassword"
                            name="confirm_password"
                            required
                            minlength="6"
                        >

                    </div>


                    <button
                        type="submit"
                        class="btn btn-primary"
                    >

                        Change Password

                    </button>


                    <div
                        id="passwordMessage"
                        class="form-message"
                    ></div>

                </form>

            </div>


            <div class="table-card">

                <div class="table-header">

                    <div>

                        <h3>
                            Session
                        </h3>

                        <p>
                            End the current admin
                            session.
                        </p>

                    </div>

                </div>


                <button
                    type="button"
                    class="btn btn-danger"
                    id="logoutButton"
                >

                    Logout

                </button>

            </div>

        </div>

    `;


    const passwordForm =
        document.getElementById(
            "changePasswordForm"
        );


    if (passwordForm) {

        passwordForm.addEventListener(
            "submit",
            changeAdminPassword
        );

    }


    const logoutButton =
        document.getElementById(
            "logoutButton"
        );


    if (logoutButton) {

        logoutButton.addEventListener(
            "click",
            logoutAdmin
        );

    }

}



async function changeAdminPassword(
    event
) {

    event.preventDefault();


    const currentPassword =
        document.getElementById(
            "currentPassword"
        )?.value;


    const newPassword =
        document.getElementById(
            "newPassword"
        )?.value;


    const confirmPassword =
        document.getElementById(
            "confirmPassword"
        )?.value;


    const message =
        document.getElementById(
            "passwordMessage"
        );


    if (
        !currentPassword ||
        !newPassword ||
        !confirmPassword
    ) {

        if (message) {

            message.textContent =
                "Please fill all password fields.";

        }

        return;

    }


    if (
        newPassword !==
        confirmPassword
    ) {

        if (message) {

            message.textContent =
                "New password and confirm password do not match.";

        }

        return;

    }


    if (newPassword.length < 6) {

        if (message) {

            message.textContent =
                "New password must contain at least 6 characters.";

        }

        return;

    }


    try {

        const response =
            await fetch(
                `${API_BASE_URL}/api/admin/change-password`,
                {
                    method: "PUT",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body: JSON.stringify({

                        current_password:
                            currentPassword,

                        new_password:
                            newPassword

                    })

                }
            );


        const data =
            await response.json()
                .catch(
                    function() {
                        return {};
                    }
                );


        if (!response.ok) {

            throw new Error(
                data.message ||
                data.error ||
                "Unable to change password."
            );

        }


        if (message) {

            message.textContent =
                data.message ||
                "Password changed successfully.";

        }


        document.getElementById(
            "changePasswordForm"
        )?.reset();

    }

    catch (error) {

        console.error(
            "Change password error:",
            error
        );


        if (message) {

            message.textContent =
                error.message ||
                "Unable to change password.";

        }

    }

}



async function logoutAdmin() {

    const confirmed =
        window.confirm(
            "Are you sure you want to logout?"
        );


    if (!confirmed) {
        return;
    }


    try {

        await fetch(
            `${API_BASE_URL}/api/admin/logout`,
            {
                method: "POST",
                headers: {
                    "Content-Type":
                        "application/json"
                }
            }
        );

    }

    catch (error) {

        console.error(
            "Logout request error:",
            error
        );

    }


    window.location.href = "/";

}



// ============================================================
// NAVIGATION
// ============================================================

function setupNavigation() {

    const menuHandlers = {

        dashboardMenu:
            showDashboardPage,

        residentsMenu:
            showResidentsPage,

        vehiclesMenu:
            showVehiclesPage,

        guestRequestsMenu:
            showGuestRequestsPage,

        parkingManagementMenu:
            showParkingManagementPage,

        entryExitRecordsMenu:
            showEntryExitRecordsPage,

        parkingViolationsMenu:
            showParkingViolationsPage,

        analyticsForecastingMenu:
            showAnalyticsPage,

        reportsMenu:
            showReportsPage,

        adminSettingsMenu:
            showAdminSettingsPage

    };


    Object.keys(menuHandlers)
        .forEach(
            function(menuId) {

                const menu =
                    document.getElementById(
                        menuId
                    );


                if (!menu) {
                    return;
                }


                menu.addEventListener(
                    "click",
                    function(event) {

                        event.preventDefault();


                        const handler =
                            menuHandlers[menuId];


                        if (
                            typeof handler ===
                            "function"
                        ) {

                            handler();

                        }

                    }
                );

            }
        );

}



// ============================================================
// ADD RESIDENT BUTTON
// ============================================================

function setupAddResidentButton() {

    const buttons =
    document.querySelectorAll(
        "#openResidentBtn, #addResidentButton, .add-resident-button, [data-action='add-resident']"
    );


    buttons.forEach(
        function(button) {

            button.addEventListener(
                "click",
                function(event) {

                    event.preventDefault();

                    openResidentModal();

                }
            );

        }
    );

}



// ============================================================
// MODAL EVENT SETUP
// ============================================================

function setupModalEvents() {

    const closeButton =
        document.getElementById(
            "closeResidentModal"
        );


    if (closeButton) {

        closeButton.addEventListener(
            "click",
            closeResidentModal
        );

    }


    const cancelButton =
        document.getElementById(
            "cancelResidentButton"
        );


    if (cancelButton) {

        cancelButton.addEventListener(
            "click",
            closeResidentModal
        );

    }


    const form =
        document.getElementById(
            "residentForm"
        );


    if (form) {

        form.addEventListener(
            "submit",
            addResident
        );

    }


    const modal =
        document.getElementById(
            "residentModal"
        );


    if (modal) {

        modal.addEventListener(
            "click",
            function(event) {

                if (
                    event.target ===
                    modal
                ) {

                    closeResidentModal();

                }

            }
        );

    }

}



// ============================================================
// GLOBAL CLICK HANDLERS
// ============================================================

function setupGlobalEvents() {

    document.addEventListener(
        "keydown",
        function(event) {

            if (
                event.key ===
                "Escape"
            ) {

                closeResidentModal();

            }

        }
    );


    document.addEventListener(
        "click",
        function(event) {

            const button =
                event.target.closest(
                    "[data-action='add-resident']"
                );


            if (button) {

                event.preventDefault();

                openResidentModal();

            }

        }
    );

}



// ============================================================
// INITIALIZE DASHBOARD
// ============================================================

async function initializeDashboard() {

    const main =
        document.querySelector(".main");


    if (main) {

        dashboardHomeMarkup =
            main.innerHTML;

    }


    setupNavigation();

    setupModalEvents();

    setupAddResidentButton();

    setupGlobalEvents();


    await loadDashboardStats();

    await loadActiveParkingVehicles();


    startDashboardLiveRefresh();

}



// ============================================================
// DOM READY
// ============================================================

document.addEventListener(
    "DOMContentLoaded",
    function() {

        initializeDashboard();

    }
);